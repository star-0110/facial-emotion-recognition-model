from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import (
    ArtifactBundle,
    default_label_map,
    save_artifact,
    validate_label_map,
)
from src.ml.data import VALID_MODES, load_rafdb
from src.ml.ensembles import (
    BaseModelSpec,
    OOFStackingEnsemble,
    SoftVotingEnsemble,
    _predict_aligned,
    default_diverse_base_specs,
    evaluate_ensemble_head_validation,
    optimize_soft_voting_weights,
    run_ensemble_cv,
)
from src.ml.evaluation import (
    LABELS,
    _stack_with_auxiliary,
    compute_calibration_reliability,
    compute_metrics,
)
from src.ml.features import DIM_REDUCTION_PREPROCESS, VALID_PREPROCESS
from src.ml.imbalance import VALID_SAMPLERS, VALID_WEIGHTING_STRATEGIES
from src.ml.models import ALL_MODELS
from src.ml.postprocess import (
    PostprocessPipeline,
    evaluate_oof_postprocess,
    parse_postprocess_spec,
)


class SinglePassTestEvaluator:
    """Guard enforcing at most a single held-out evaluation pass on test_clean."""

    def __init__(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        *,
        n_bins: int = 10,
    ) -> None:
        self._x_test = np.asarray(x_test, dtype=np.float32)
        self._y_test = np.asarray(y_test, dtype=np.int64)
        self._n_bins = int(n_bins)
        self.eval_passes: int = 0

    def evaluate(self, bundles: Mapping[str, Any]) -> dict[str, Any]:
        if self.eval_passes >= 1:
            raise RuntimeError(
                "Held-out test_clean may only be evaluated in a single clean pass"
            )
        self.eval_passes += 1
        results: dict[str, Any] = {}
        labels_list = list(LABELS)
        for role, bundle in bundles.items():
            raw_probs = bundle.predict_proba(self._x_test, apply_postprocess=False)
            raw_preds = bundle.predict(self._x_test, apply_postprocess=False)
            post_probs = bundle.predict_proba(self._x_test, apply_postprocess=True)
            post_preds = bundle.predict(self._x_test, apply_postprocess=True)

            results[role] = {
                "raw": compute_metrics(self._y_test, raw_preds),
                "raw_extra": {
                    "log_loss": float(log_loss(self._y_test, raw_probs, labels=labels_list)),
                    "calibration_reliability": compute_calibration_reliability(
                        self._y_test, raw_probs, n_bins=self._n_bins
                    ),
                },
                "postprocessed": compute_metrics(self._y_test, post_preds),
                "postprocessed_extra": {
                    "log_loss": float(log_loss(self._y_test, post_probs, labels=labels_list)),
                    "calibration_reliability": compute_calibration_reliability(
                        self._y_test, post_probs, n_bins=self._n_bins
                    ),
                },
            }
        return results


def _load_label_map(project_root: Path) -> dict[str, Any]:
    path = project_root / "outputs" / "label_map.json"
    if path.is_file():
        return validate_label_map(json.loads(path.read_text(encoding="utf-8")))
    return default_label_map()


def _parse_base_models_arg(
    raw_arg: str | None,
    *,
    seed: int,
) -> tuple[BaseModelSpec, ...]:
    if raw_arg is None:
        return default_diverse_base_specs(seed=seed)

    stripped = raw_arg.lstrip()
    if stripped.startswith("["):
        raw_text = raw_arg
    else:
        candidate_path = Path(raw_arg)
        try:
            is_file = candidate_path.is_file()
        except OSError:
            is_file = False
        raw_text = candidate_path.read_text(encoding="utf-8") if is_file else raw_arg

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--base-models-json must be valid JSON or a JSON file: {exc}") from exc

    if not isinstance(parsed, list) or not parsed:
        raise SystemExit("--base-models-json must be a non-empty JSON array of BaseModelSpec objects")

    specs: list[BaseModelSpec] = []
    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise SystemExit(f"--base-models-json item #{idx} must be a JSON object")
        try:
            specs.append(BaseModelSpec(**entry))
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid BaseModelSpec at index {idx}: {exc}") from exc
    return tuple(specs)


def _run_soft_voting_cv(
    x: np.ndarray,
    y: np.ndarray,
    base_specs: Sequence[BaseModelSpec],
    *,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]],
    explicit_weights: list[float] | None,
    optimize_weights: bool,
    n_splits: int,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    if not optimize_weights:
        ens = SoftVotingEnsemble(base_specs, weights=explicit_weights, seed=seed)
        cv = run_ensemble_cv(
            x,
            y,
            ens,
            auxiliary_datasets=auxiliary_datasets,
            n_splits=n_splits,
            seed=seed,
        )
        n_models = len(base_specs)
        if explicit_weights is None:
            resolved = [1.0 / n_models] * n_models
        else:
            arr = np.asarray(explicit_weights, dtype=np.float64)
            resolved = (arr / float(arr.sum())).tolist()
        return cv, resolved

    # Strictly cross-fitted OOF weight search: fit base models per outer fold,
    # optimize weights strictly on complementary folds for each held-out fold.
    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    n_samples = x_arr.shape[0]
    n_models = len(base_specs)
    n_classes = len(LABELS)

    base_oof = [np.zeros((n_samples, n_classes), dtype=np.float64) for _ in range(n_models)]
    fold_indices: list[list[int]] = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_arr, y_arr)):
        fit_x, fit_y = _stack_with_auxiliary(
            x_arr[train_idx], y_arr[train_idx], auxiliary_datasets
        )
        fold_indices.append(val_idx.tolist())
        for m_idx, spec in enumerate(base_specs):
            pipe = spec.build_pipeline(seed=seed + fold_idx + m_idx, y_train=fit_y)
            pipe.fit(fit_x, fit_y)
            base_oof[m_idx][val_idx] = _predict_aligned(
                pipe, x_arr[val_idx], n_classes=n_classes
            )

    blended_oof = np.zeros((n_samples, n_classes), dtype=np.float64)
    for val_list in fold_indices:
        val_arr = np.asarray(val_list, dtype=np.int64)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[val_arr] = False
        fold_weights = optimize_soft_voting_weights(
            [p[train_mask] for p in base_oof],
            y_arr[train_mask],
        )
        fold_blend = np.zeros((val_arr.shape[0], n_classes), dtype=np.float64)
        for m_idx, w in enumerate(fold_weights):
            fold_blend += float(w) * base_oof[m_idx][val_arr]
        fold_blend /= fold_blend.sum(axis=1, keepdims=True)
        blended_oof[val_arr] = fold_blend

    final_weights = optimize_soft_voting_weights(base_oof, y_arr).tolist()
    preds = np.argmax(blended_oof, axis=1).astype(np.int64)
    return (
        {
            "probabilities": blended_oof,
            "predictions": preds,
            "metrics": compute_metrics(y_arr, preds),
            "fold_indices": fold_indices,
        },
        final_weights,
    )


def _summarize_cv_candidate(
    cv_result: dict[str, Any],
    y_true: np.ndarray,
    *,
    postprocess_method: str,
    n_bins: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pp = evaluate_oof_postprocess(
        cv_result["probabilities"],
        y_true,
        method=postprocess_method,
        fold_indices=cv_result["fold_indices"],
    )
    summary = {
        "postprocess": postprocess_method,
        "calibrator": pp["calibrator"],
        "adjustment": pp["adjustment"],
        "evaluation_mode": pp["evaluation_mode"],
        "before": pp["before"],
        "after": pp["after"],
        "delta": pp["delta"],
        "before_log_loss": pp["before_log_loss"],
        "after_log_loss": pp["after_log_loss"],
        "postprocess_params": pp["fitted_params"],
        "calibration_reliability": compute_calibration_reliability(
            y_true, pp["probabilities"], n_bins=n_bins
        ),
        "raw_calibration_reliability": compute_calibration_reliability(
            y_true, cv_result["probabilities"], n_bins=n_bins
        ),
    }
    return summary, pp


def _selection_key(cv_summary: Mapping[str, Any]) -> tuple[float, float, float, float]:
    after = cv_summary["after"]
    return (
        float(after["macro_f1"]),
        float(after["excl_neutral_macro_f1"]),
        float(after["accuracy"]),
        -float(cv_summary["after_log_loss"]),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible classical ML training CLI: 5-fold CV + OOF post-processing, "
            "1:1 head-validation comparison, compressed artifact export, and single "
            "clean held-out test_clean evaluation."
        )
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--mode", choices=VALID_MODES, default="harmonized")
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")

    parser.add_argument("--standalone-model", choices=ALL_MODELS, default="shrinkage_lda")
    parser.add_argument("--standalone-preprocess", choices=VALID_PREPROCESS, default="raw")
    parser.add_argument("--standalone-pca-components", type=int, default=None)
    parser.add_argument(
        "--standalone-weighting",
        choices=VALID_WEIGHTING_STRATEGIES,
        default="unweighted",
    )
    parser.add_argument("--standalone-effective-beta", type=float, default=0.999)
    parser.add_argument("--standalone-sampler", choices=VALID_SAMPLERS, default="none")

    parser.add_argument(
        "--base-models-json",
        type=str,
        default=None,
        help="Optional JSON string or path to JSON list of BaseModelSpec dicts for ensembles.",
    )
    parser.add_argument(
        "--soft-voting-weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional explicit non-negative weights for SoftVotingEnsemble.",
    )
    parser.add_argument(
        "--optimize-soft-voting-weights",
        action="store_true",
        help="Optimize soft-voting weights via strictly cross-fitted OOF coordinate search.",
    )
    parser.add_argument("--stacking-splits", type=int, default=3)
    parser.add_argument("--stacking-meta-c", type=float, default=1.0)

    parser.add_argument("--postprocess", type=str, default="temperature+logit_bias")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--output-summary", type=Path, default=None)
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Skip held-out test_clean evaluation (default: run single clean pass).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)

    if args.n_splits < 2:
        raise SystemExit("--n-splits must be >= 2")
    if args.stacking_splits < 2:
        raise SystemExit("--stacking-splits must be >= 2")
    if args.calibration_bins < 1:
        raise SystemExit("--calibration-bins must be >= 1")
    if args.standalone_preprocess in DIM_REDUCTION_PREPROCESS and (
        args.standalone_pca_components is None or args.standalone_pca_components <= 0
    ):
        raise SystemExit(
            f"--standalone-pca-components must be positive for --standalone-preprocess "
            f"{args.standalone_preprocess}"
        )
    if args.soft_voting_weights is not None and args.optimize_soft_voting_weights:
        raise SystemExit(
            "Cannot combine --soft-voting-weights with --optimize-soft-voting-weights"
        )
    try:
        parse_postprocess_spec(args.postprocess)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    project_root = args.project_root.resolve()
    artifact_dir = (
        args.artifact_dir
        if args.artifact_dir is not None
        else project_root / "outputs" / "ml"
    )
    summary_path = (
        args.output_summary
        if args.output_summary is not None
        else artifact_dir / "train_summary.json"
    )

    data = load_rafdb(
        mode=args.mode,
        project_root=project_root,
        include_fer2013=args.include_fer2013,
        include_affectnet=args.include_affectnet,
    )
    label_map = _load_label_map(project_root)
    embedding_dim = int(data.train_embeddings.shape[1])

    standalone_spec = BaseModelSpec(
        name=f"{args.standalone_model}_{args.standalone_preprocess}",
        model_name=args.standalone_model,
        preprocess=args.standalone_preprocess,
        pca_components=args.standalone_pca_components,
        weighting=args.standalone_weighting,
        effective_beta=args.standalone_effective_beta,
        sampler=args.standalone_sampler,
    )
    base_specs = _parse_base_models_arg(args.base_models_json, seed=args.seed)

    # 1. Outer Stratified CV + nested cross-fitted OOF post-processing (zero test_clean access)
    standalone_cv = run_ensemble_cv(
        data.train_embeddings,
        data.train_labels,
        standalone_spec,
        auxiliary_datasets=data.auxiliary_datasets,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    standalone_cv_summary, _ = _summarize_cv_candidate(
        standalone_cv,
        data.train_labels,
        postprocess_method=args.postprocess,
        n_bins=args.calibration_bins,
    )

    soft_voting_cv, soft_voting_weights = _run_soft_voting_cv(
        data.train_embeddings,
        data.train_labels,
        base_specs,
        auxiliary_datasets=data.auxiliary_datasets,
        explicit_weights=args.soft_voting_weights,
        optimize_weights=args.optimize_soft_voting_weights,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    soft_voting_cv_summary, _ = _summarize_cv_candidate(
        soft_voting_cv,
        data.train_labels,
        postprocess_method=args.postprocess,
        n_bins=args.calibration_bins,
    )
    soft_voting_cv_summary["weights"] = soft_voting_weights

    stacking_template = OOFStackingEnsemble(
        base_specs,
        meta_C=args.stacking_meta_c,
        n_splits=args.stacking_splits,
        seed=args.seed,
    )
    stacking_cv = run_ensemble_cv(
        data.train_embeddings,
        data.train_labels,
        stacking_template,
        auxiliary_datasets=data.auxiliary_datasets,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    stacking_cv_summary, _ = _summarize_cv_candidate(
        stacking_cv,
        data.train_labels,
        postprocess_method=args.postprocess,
        n_bins=args.calibration_bins,
    )

    # 2. 1:1 comparison on existing PyTorch head validation split (strictly fit on head_train)
    head_val_y = data.full_train_labels[np.asarray(data.head_val_indices, dtype=np.int64)]
    head_candidates: dict[str, Any] = {
        "standalone": standalone_spec,
        "soft_voting_ensemble": SoftVotingEnsemble(
            base_specs,
            weights=(
                args.soft_voting_weights
                if not args.optimize_soft_voting_weights
                else None
            ),
            seed=args.seed,
        ),
        "oof_stacking_ensemble": stacking_template,
    }
    head_postprocess_splits = min(3, args.n_splits)
    if args.optimize_soft_voting_weights:
        head_train_idx = np.asarray(data.head_train_indices, dtype=np.int64)
        _, head_sv_weights = _run_soft_voting_cv(
            data.full_train_embeddings[head_train_idx],
            data.full_train_labels[head_train_idx],
            base_specs,
            auxiliary_datasets=data.auxiliary_datasets,
            explicit_weights=None,
            optimize_weights=True,
            n_splits=head_postprocess_splits,
            seed=args.seed,
        )
        head_candidates["soft_voting_ensemble"] = SoftVotingEnsemble(
            base_specs, weights=head_sv_weights, seed=args.seed
        )

    head_val_comparison: dict[str, Any] = {}
    labels_list = list(LABELS)
    for key, candidate in head_candidates.items():
        hv = evaluate_ensemble_head_validation(
            data.full_train_embeddings,
            data.full_train_labels,
            data.head_train_indices,
            data.head_val_indices,
            candidate,
            auxiliary_datasets=data.auxiliary_datasets,
            postprocess_method=args.postprocess,
            postprocess_n_splits=head_postprocess_splits,
            seed=args.seed,
        )
        head_val_comparison[key] = {
            "raw_metrics": hv["raw_metrics"],
            "metrics": hv["metrics"],
            "raw_log_loss": float(log_loss(head_val_y, hv["raw_probabilities"], labels=labels_list)),
            "log_loss": float(log_loss(head_val_y, hv["probabilities"], labels=labels_list)),
            "postprocess_params": hv["postprocess_params"],
            "calibration_reliability": compute_calibration_reliability(
                head_val_y, hv["probabilities"], n_bins=args.calibration_bins
            ),
        }

    # 3. Select winners strictly by CV OOF Macro-F1 (never peeking at test_clean)
    ensemble_cv_map = {
        "soft_voting_ensemble": (soft_voting_cv, soft_voting_cv_summary),
        "oof_stacking_ensemble": (stacking_cv, stacking_cv_summary),
    }
    winning_ensemble_key = max(
        ensemble_cv_map.keys(),
        key=lambda k: _selection_key(ensemble_cv_map[k][1]),
    )
    winning_ensemble_cv, winning_ensemble_cv_summary = ensemble_cv_map[winning_ensemble_key]

    # 4. Refit final winning standalone & ensemble on full deduplicated training set (+ aux)
    #    and fit final OOF post-processors strictly on training OOF probabilities
    full_fit_x, full_fit_y = _stack_with_auxiliary(
        data.train_embeddings, data.train_labels, data.auxiliary_datasets
    )

    final_standalone_est = standalone_spec.build_pipeline(
        seed=args.seed, y_train=full_fit_y
    ).fit(full_fit_x, full_fit_y)
    final_standalone_post = PostprocessPipeline(method=args.postprocess).fit(
        standalone_cv["probabilities"], data.train_labels
    )

    if winning_ensemble_key == "soft_voting_ensemble":
        final_ensemble_est: Any = SoftVotingEnsemble(
            base_specs, weights=soft_voting_weights, seed=args.seed
        ).fit(full_fit_x, full_fit_y)
    else:
        final_ensemble_est = OOFStackingEnsemble(
            base_specs,
            meta_C=args.stacking_meta_c,
            n_splits=args.stacking_splits,
            seed=args.seed,
        ).fit(full_fit_x, full_fit_y)

    final_ensemble_post = PostprocessPipeline(method=args.postprocess).fit(
        winning_ensemble_cv["probabilities"], data.train_labels
    )

    standalone_bundle = ArtifactBundle(
        estimator=final_standalone_est,
        postprocess=final_standalone_post,
        metadata={
            "artifact_type": "standalone",
            "model_name": standalone_spec.model_name,
            "rafdb_mode": args.mode,
            "embedding_dim": embedding_dim,
            "preprocess": standalone_spec.preprocess,
            "pca_components": standalone_spec.pca_components,
            "base_models": [standalone_spec.to_dict()],
            "label_map": label_map,
            "cv_summary": standalone_cv_summary,
            "head_val_summary": head_val_comparison["standalone"],
            "test_clean_summary": None,
            "seed": args.seed,
        },
    )

    ensemble_bundle = ArtifactBundle(
        estimator=final_ensemble_est,
        postprocess=final_ensemble_post,
        metadata={
            "artifact_type": winning_ensemble_key,
            "model_name": winning_ensemble_key,
            "rafdb_mode": args.mode,
            "embedding_dim": embedding_dim,
            "preprocess": "heterogeneous",
            "pca_components": None,
            "base_models": [spec.to_dict() for spec in base_specs],
            "label_map": label_map,
            "cv_summary": winning_ensemble_cv_summary,
            "head_val_summary": head_val_comparison[winning_ensemble_key],
            "test_clean_summary": None,
            "seed": args.seed,
        },
    )

    # 5. Execute single clean held-out evaluation pass on test_clean (unless skipped)
    test_evaluator = SinglePassTestEvaluator(
        data.test_embeddings,
        data.test_labels,
        n_bins=args.calibration_bins,
    )
    test_clean_evaluation: dict[str, Any] | None = None
    if not args.skip_test_eval:
        test_clean_evaluation = test_evaluator.evaluate(
            {
                "standalone": standalone_bundle,
                "ensemble": ensemble_bundle,
            }
        )
        standalone_bundle.metadata["test_clean_summary"] = test_clean_evaluation["standalone"]
        ensemble_bundle.metadata["test_clean_summary"] = test_clean_evaluation["ensemble"]

    # 6. Serialize compressed .joblib artifacts + validated sibling .meta.json manifests
    standalone_art_path, standalone_man_path = save_artifact(
        standalone_bundle,
        artifact_dir / "best_standalone.joblib",
    )
    ensemble_art_path, ensemble_man_path = save_artifact(
        ensemble_bundle,
        artifact_dir / "best_ensemble.joblib",
    )

    standalone_manifest = json.loads(standalone_man_path.read_text(encoding="utf-8"))
    ensemble_manifest = json.loads(ensemble_man_path.read_text(encoding="utf-8"))

    def _rel(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(project_root))
        except ValueError:
            return str(path)

    elapsed = time.perf_counter() - t0
    summary_payload: dict[str, Any] = {
        "metadata": {
            "seed": args.seed,
            "mode": args.mode,
            "embedding_dim": embedding_dim,
            "n_splits": args.n_splits,
            "stacking_splits": args.stacking_splits,
            "stacking_meta_c": args.stacking_meta_c,
            "postprocess": args.postprocess,
            "optimize_soft_voting_weights": bool(args.optimize_soft_voting_weights),
            "include_fer2013": bool(args.include_fer2013),
            "include_affectnet": bool(args.include_affectnet),
            "train_rows_dedup": int(data.train_embeddings.shape[0]),
            "head_train_rows": len(data.head_train_indices),
            "head_val_rows": len(data.head_val_indices),
            "test_rows_clean": int(data.test_embeddings.shape[0]),
            "test_clean_eval_passes": int(test_evaluator.eval_passes),
            "class_names": list(label_map["names"]),
            "elapsed_seconds": round(elapsed, 4),
        },
        "standalone_spec": standalone_spec.to_dict(),
        "ensemble_base_specs": [spec.to_dict() for spec in base_specs],
        "cv_comparison": {
            "standalone": standalone_cv_summary,
            "soft_voting_ensemble": soft_voting_cv_summary,
            "oof_stacking_ensemble": stacking_cv_summary,
        },
        "head_val_comparison": head_val_comparison,
        "selection": {
            "criterion": "cv_oof_after_macro_f1",
            "winning_standalone": standalone_spec.name,
            "winning_ensemble": winning_ensemble_key,
            "winning_standalone_cv_macro_f1": standalone_cv_summary["after"]["macro_f1"],
            "winning_ensemble_cv_macro_f1": winning_ensemble_cv_summary["after"]["macro_f1"],
        },
        "artifacts": {
            "standalone": {
                "artifact_path": _rel(standalone_art_path),
                "manifest_path": _rel(standalone_man_path),
                "artifact_sha256": standalone_manifest["artifact_sha256"],
            },
            "ensemble": {
                "artifact_path": _rel(ensemble_art_path),
                "manifest_path": _rel(ensemble_man_path),
                "artifact_sha256": ensemble_manifest["artifact_sha256"],
            },
        },
        "test_clean_evaluation": test_clean_evaluation,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
