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
    _normalize_weights,
    _predict_aligned,
    default_diverse_base_specs,
    evaluate_ensemble_head_validation,
    optimize_soft_voting_weights,
    run_ensemble_cv,
)
from src.ml.evaluation import (
    LABELS,
    _stack_with_auxiliary,
    _validate_auxiliary_datasets,
    compute_calibration_reliability,
    compute_metrics,
)
from src.ml.features import DIM_REDUCTION_PREPROCESS, VALID_PREPROCESS
from src.ml.imbalance import VALID_SAMPLERS, VALID_WEIGHTING_STRATEGIES
from src.ml.models import ALL_MODELS, build_model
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
            raw_preds = np.argmax(raw_probs, axis=1).astype(np.int64)
            postprocess = getattr(bundle, "postprocess", None)
            if postprocess is not None:
                post_probs = postprocess.transform_proba(raw_probs)
                post_preds = postprocess.predict(raw_probs)
            else:
                post_probs = raw_probs
                post_preds = raw_preds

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


def _blend_weighted_probs(
    base_probs: Sequence[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    n_samples, n_classes = base_probs[0].shape
    blended = np.zeros((n_samples, n_classes), dtype=np.float64)
    for m_idx, w in enumerate(weights):
        weight = float(w)
        if weight == 0.0:
            continue
        blended += weight * base_probs[m_idx]
    row_sums = blended.sum(axis=1, keepdims=True)
    if (
        not np.all(np.isfinite(blended))
        or np.any(blended < 0.0)
        or np.any(row_sums <= 0.0)
    ):
        raise RuntimeError("Soft-voting blend produced invalid probability rows")
    return blended / row_sums


def _run_shared_ensembles_cv(
    x: np.ndarray,
    y: np.ndarray,
    base_specs: Sequence[BaseModelSpec],
    *,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    explicit_weights: list[float] | None = None,
    optimize_weights: bool = False,
    stacking_meta_c: float = 1.0,
    n_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 42,
    include_stacking: bool = True,
    outer_folds: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Run leak-free outer CV sharing outer- and inner-fold base fits across SoftVoting & Stacking.

    When ``optimize_weights=True``, each outer fold optimizes soft-voting weights strictly on
    inner OOF base predictions generated inside that outer fold's ``train_idx`` (zero leakage
    from ``val_idx``). Those same inner OOF predictions and outer-fold refitted base pipelines
    are shared directly with ``OOFStackingEnsemble`` CV when ``include_stacking=True``.
    """
    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_arr.shape[1])

    n_samples = x_arr.shape[0]
    n_models = len(base_specs)
    n_classes = len(LABELS)
    fixed_weights = (
        None if optimize_weights else _normalize_weights(explicit_weights, n_models)
    )
    need_inner_oof = bool(optimize_weights or include_stacking)

    if outer_folds is not None:
        resolved_folds = [
            (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
            for tr, va in outer_folds
        ]
    else:
        outer_skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        resolved_folds = list(outer_skf.split(x_arr, y_arr))

    base_outer_oof = [
        np.zeros((n_samples, n_classes), dtype=np.float64) for _ in range(n_models)
    ]
    soft_voting_oof = np.zeros((n_samples, n_classes), dtype=np.float64)
    stacking_oof = (
        np.zeros((n_samples, n_classes), dtype=np.float64) if include_stacking else None
    )
    fold_indices: list[list[int]] = []
    soft_voting_fold_weights: list[list[float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(resolved_folds):
        fold_seed = seed + fold_idx
        fold_indices.append(val_idx.tolist())
        x_tr_primary = x_arr[train_idx]
        y_tr_primary = y_arr[train_idx]
        x_va = x_arr[val_idx]

        inner_base_oof: list[np.ndarray] | None = None
        if need_inner_oof:
            inner_skf = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=fold_seed
            )
            inner_base_oof = [
                np.zeros((train_idx.shape[0], n_classes), dtype=np.float64)
                for _ in range(n_models)
            ]
            for inner_idx, (in_tr, in_va) in enumerate(
                inner_skf.split(x_tr_primary, y_tr_primary)
            ):
                in_fit_x, in_fit_y = _stack_with_auxiliary(
                    x_tr_primary[in_tr], y_tr_primary[in_tr], validated_aux
                )
                for m_idx, spec in enumerate(base_specs):
                    in_pipe = spec.build_pipeline(
                        seed=fold_seed + inner_idx * 100 + m_idx,
                        y_train=in_fit_y,
                    )
                    in_pipe.fit(in_fit_x, in_fit_y)
                    inner_base_oof[m_idx][in_va] = _predict_aligned(
                        in_pipe, x_tr_primary[in_va], n_classes=n_classes
                    )

        fit_x, fit_y = _stack_with_auxiliary(x_tr_primary, y_tr_primary, validated_aux)
        val_base_probs: list[np.ndarray] = []
        for m_idx, spec in enumerate(base_specs):
            outer_pipe = spec.build_pipeline(
                seed=fold_seed + 10000 + m_idx,
                y_train=fit_y,
            )
            outer_pipe.fit(fit_x, fit_y)
            val_p = _predict_aligned(outer_pipe, x_va, n_classes=n_classes)
            val_base_probs.append(val_p)
            base_outer_oof[m_idx][val_idx] = val_p

        if optimize_weights:
            assert inner_base_oof is not None
            fold_weights = optimize_soft_voting_weights(inner_base_oof, y_tr_primary)
        else:
            assert fixed_weights is not None
            fold_weights = fixed_weights

        soft_voting_fold_weights.append(fold_weights.tolist())
        soft_voting_oof[val_idx] = _blend_weighted_probs(val_base_probs, fold_weights)

        if include_stacking:
            assert inner_base_oof is not None and stacking_oof is not None
            meta_est = build_model(
                "logistic_regression",
                seed=fold_seed,
                params={"C": float(stacking_meta_c)},
            )
            meta_est.fit(np.hstack(inner_base_oof), y_tr_primary)
            stacking_oof[val_idx] = _predict_aligned(
                meta_est, np.hstack(val_base_probs), n_classes=n_classes
            )

    if optimize_weights:
        final_weights = optimize_soft_voting_weights(base_outer_oof, y_arr).tolist()
    else:
        assert fixed_weights is not None
        final_weights = fixed_weights.tolist()

    sv_preds = np.argmax(soft_voting_oof, axis=1).astype(np.int64)
    result: dict[str, Any] = {
        "soft_voting_cv": {
            "probabilities": soft_voting_oof,
            "predictions": sv_preds,
            "metrics": compute_metrics(y_arr, sv_preds),
            "fold_indices": fold_indices,
            "fold_weights": soft_voting_fold_weights,
        },
        "soft_voting_weights": final_weights,
        "base_outer_oof": base_outer_oof,
    }
    if include_stacking and stacking_oof is not None:
        st_preds = np.argmax(stacking_oof, axis=1).astype(np.int64)
        result["stacking_cv"] = {
            "probabilities": stacking_oof,
            "predictions": st_preds,
            "metrics": compute_metrics(y_arr, st_preds),
            "fold_indices": fold_indices,
        }
    return result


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
    inner_splits: int = 3,
    outer_folds: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]]
    | None = None,
) -> tuple[dict[str, Any], list[float]]:
    shared = _run_shared_ensembles_cv(
        x,
        y,
        base_specs,
        auxiliary_datasets=auxiliary_datasets,
        explicit_weights=explicit_weights,
        optimize_weights=optimize_weights,
        n_splits=n_splits,
        inner_splits=inner_splits,
        seed=seed,
        include_stacking=False,
        outer_folds=outer_folds,
    )
    return shared["soft_voting_cv"], shared["soft_voting_weights"]


def _evaluate_shared_ensembles_head_validation(
    x_full: np.ndarray,
    y_full: np.ndarray,
    head_train_indices: Sequence[int],
    head_val_indices: Sequence[int],
    base_specs: Sequence[BaseModelSpec],
    *,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]],
    explicit_weights: list[float] | None,
    optimize_weights: bool,
    stacking_meta_c: float,
    postprocess_method: str,
    postprocess_n_splits: int,
    inner_splits: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Fit soft-voting & stacking ensembles + post-processing strictly inside head_train, score head_val."""
    x_arr = np.asarray(x_full, dtype=np.float32)
    y_arr = np.asarray(y_full, dtype=np.int64)
    train_idx = list(head_train_indices)
    val_idx = list(head_val_indices)
    if len(set(train_idx)) != len(train_idx):
        raise ValueError("Head train indices contain duplicates")
    if len(set(val_idx)) != len(val_idx):
        raise ValueError("Head validation indices contain duplicates")
    if set(train_idx).intersection(val_idx):
        raise ValueError("Head train and validation indices overlap")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_arr.shape[1])

    x_head_train = x_arr[np.asarray(train_idx, dtype=np.int64)]
    y_head_train = y_arr[np.asarray(train_idx, dtype=np.int64)]
    x_head_val = x_arr[np.asarray(val_idx, dtype=np.int64)]
    y_head_val = y_arr[np.asarray(val_idx, dtype=np.int64)]
    n_classes = len(LABELS)

    # Strictly nested CV inside head_train for leak-free weights, meta-features, and post-processing
    head_shared = _run_shared_ensembles_cv(
        x_head_train,
        y_head_train,
        base_specs,
        auxiliary_datasets=validated_aux,
        explicit_weights=explicit_weights,
        optimize_weights=optimize_weights,
        stacking_meta_c=stacking_meta_c,
        n_splits=postprocess_n_splits,
        inner_splits=inner_splits,
        seed=seed,
        include_stacking=True,
    )

    # Single refit of base pipelines on head_train (+ aux), shared across both ensembles
    fit_x, fit_y = _stack_with_auxiliary(x_head_train, y_head_train, validated_aux)
    head_val_base_probs: list[np.ndarray] = []
    for m_idx, spec in enumerate(base_specs):
        pipe = spec.build_pipeline(seed=seed + 10000 + m_idx, y_train=fit_y)
        pipe.fit(fit_x, fit_y)
        head_val_base_probs.append(_predict_aligned(pipe, x_head_val, n_classes=n_classes))

    sv_weights = np.asarray(head_shared["soft_voting_weights"], dtype=np.float64)
    sv_raw_probs = _blend_weighted_probs(head_val_base_probs, sv_weights)

    head_meta_est = build_model(
        "logistic_regression",
        seed=seed,
        params={"C": float(stacking_meta_c)},
    )
    head_meta_est.fit(np.hstack(head_shared["base_outer_oof"]), y_head_train)
    st_raw_probs = _predict_aligned(
        head_meta_est, np.hstack(head_val_base_probs), n_classes=n_classes
    )

    def _finalize_candidate(
        raw_probs: np.ndarray,
        oof_train_probs: np.ndarray,
    ) -> dict[str, Any]:
        raw_preds = np.argmax(raw_probs, axis=1).astype(np.int64)
        raw_metrics = compute_metrics(y_head_val, raw_preds)
        if postprocess_method == "none":
            post_pipeline = PostprocessPipeline(method="none")
            final_probs = raw_probs
            final_preds = raw_preds
            final_metrics = raw_metrics
        else:
            post_pipeline = PostprocessPipeline(method=postprocess_method).fit(
                oof_train_probs, y_head_train
            )
            final_probs = post_pipeline.transform_proba(raw_probs)
            final_preds = post_pipeline.predict(raw_probs)
            final_metrics = compute_metrics(y_head_val, final_preds)
        return {
            "raw_probabilities": raw_probs,
            "raw_predictions": raw_preds,
            "raw_metrics": raw_metrics,
            "probabilities": final_probs,
            "predictions": final_preds,
            "metrics": final_metrics,
            "postprocess_params": post_pipeline.to_dict(),
        }

    return {
        "soft_voting_ensemble": _finalize_candidate(
            sv_raw_probs, head_shared["soft_voting_cv"]["probabilities"]
        ),
        "oof_stacking_ensemble": _finalize_candidate(
            st_raw_probs, head_shared["stacking_cv"]["probabilities"]
        ),
    }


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
    if args.soft_voting_weights is not None:
        try:
            _normalize_weights(args.soft_voting_weights, len(base_specs))
        except ValueError as exc:
            raise SystemExit(f"Invalid --soft-voting-weights: {exc}") from exc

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

    shared_ensembles_cv = _run_shared_ensembles_cv(
        data.train_embeddings,
        data.train_labels,
        base_specs,
        auxiliary_datasets=data.auxiliary_datasets,
        explicit_weights=args.soft_voting_weights,
        optimize_weights=args.optimize_soft_voting_weights,
        stacking_meta_c=args.stacking_meta_c,
        n_splits=args.n_splits,
        inner_splits=args.stacking_splits,
        seed=args.seed,
        include_stacking=True,
    )
    soft_voting_cv = shared_ensembles_cv["soft_voting_cv"]
    soft_voting_weights = shared_ensembles_cv["soft_voting_weights"]
    soft_voting_cv_summary, _ = _summarize_cv_candidate(
        soft_voting_cv,
        data.train_labels,
        postprocess_method=args.postprocess,
        n_bins=args.calibration_bins,
    )
    soft_voting_cv_summary["weights"] = soft_voting_weights

    stacking_cv = shared_ensembles_cv["stacking_cv"]
    stacking_cv_summary, _ = _summarize_cv_candidate(
        stacking_cv,
        data.train_labels,
        postprocess_method=args.postprocess,
        n_bins=args.calibration_bins,
    )

    # 2. 1:1 comparison on existing PyTorch head validation split (strictly fit on head_train)
    head_val_y = data.full_train_labels[np.asarray(data.head_val_indices, dtype=np.int64)]
    head_postprocess_splits = min(3, args.n_splits)
    head_inner_splits = min(args.stacking_splits, head_postprocess_splits)
    labels_list = list(LABELS)

    hv_standalone = evaluate_ensemble_head_validation(
        data.full_train_embeddings,
        data.full_train_labels,
        data.head_train_indices,
        data.head_val_indices,
        standalone_spec,
        auxiliary_datasets=data.auxiliary_datasets,
        postprocess_method=args.postprocess,
        postprocess_n_splits=head_postprocess_splits,
        seed=args.seed,
    )
    hv_ensembles = _evaluate_shared_ensembles_head_validation(
        data.full_train_embeddings,
        data.full_train_labels,
        data.head_train_indices,
        data.head_val_indices,
        base_specs,
        auxiliary_datasets=data.auxiliary_datasets,
        explicit_weights=args.soft_voting_weights,
        optimize_weights=args.optimize_soft_voting_weights,
        stacking_meta_c=args.stacking_meta_c,
        postprocess_method=args.postprocess,
        postprocess_n_splits=head_postprocess_splits,
        inner_splits=head_inner_splits,
        seed=args.seed,
    )

    head_val_comparison: dict[str, Any] = {}
    for key, hv in (
        ("standalone", hv_standalone),
        ("soft_voting_ensemble", hv_ensembles["soft_voting_ensemble"]),
        ("oof_stacking_ensemble", hv_ensembles["oof_stacking_ensemble"]),
    ):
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
