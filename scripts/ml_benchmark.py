from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import VALID_MODES, load_rafdb
from src.ml.evaluation import EvalConfig, evaluate_head_validation, run_stratified_cv
from src.ml.features import DIM_REDUCTION_PREPROCESS, VALID_PREPROCESS
from src.ml.models import (
    ALL_MODELS,
    MODEL_FAMILIES,
    get_model_family,
    get_sweep_grid,
    list_models,
)


def _dedup_preserve_order(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    ordered: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _resolve_models(
    models: list[str] | None,
    families: list[str] | None,
) -> list[str]:
    if not models and not families:
        return list(ALL_MODELS)
    selected: list[str] = []
    if families:
        for family in _dedup_preserve_order(families):
            selected.extend(list_models(family=family))
    if models:
        selected.extend(models)
    return _dedup_preserve_order(selected)


def _parse_params_override(
    params_json: str | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return (global_overrides, per_model_overrides) parsed from --params-json."""
    if params_json is None:
        return {}, {}
    try:
        parsed = json.loads(params_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--params-json must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit("--params-json must be a JSON object")
    if any(isinstance(value, dict) for value in parsed.values()):
        non_dict_keys = [key for key, value in parsed.items() if not isinstance(value, dict)]
        if non_dict_keys:
            raise SystemExit(
                "--params-json mixes per-model objects with non-object values for keys: "
                f"{non_dict_keys}"
            )
        unknown_models = [key for key in parsed if key not in ALL_MODELS]
        if unknown_models:
            raise SystemExit(
                f"--params-json contains unknown model key(s): {unknown_models}; "
                f"choose from {ALL_MODELS}"
            )
        return {}, {key: dict(value) for key, value in parsed.items()}
    return dict(parsed), {}


def _expand_feature_settings(
    preprocesses: list[str],
    pca_components: list[int] | None,
) -> list[tuple[str, int | None]]:
    needs_components = any(p in DIM_REDUCTION_PREPROCESS for p in preprocesses)
    if pca_components is not None and any(c <= 0 for c in pca_components):
        raise SystemExit("--pca-components values must all be positive integers")
    if needs_components and not pca_components:
        raise SystemExit(
            "--pca-components must be provided with positive integer(s) when "
            f"--preprocess includes any of {DIM_REDUCTION_PREPROCESS}"
        )

    dedup_components = (
        _dedup_preserve_order(pca_components) if pca_components is not None else []
    )
    settings: list[tuple[str, int | None]] = []
    for preprocess in preprocesses:
        if preprocess in DIM_REDUCTION_PREPROCESS:
            for comps in dedup_components:
                settings.append((preprocess, int(comps)))
        else:
            settings.append((preprocess, None))
    return settings


def _expand_model_param_configs(
    model_name: str,
    *,
    sweep: bool,
    global_overrides: dict[str, Any],
    per_model_overrides: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    override = {**global_overrides, **per_model_overrides.get(model_name, {})}
    if not sweep:
        return [override]

    configs: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for grid_cfg in get_sweep_grid(model_name):
        merged = {**grid_cfg, **override}
        canonical = json.dumps(merged, sort_keys=True)
        if canonical not in seen_keys:
            seen_keys.add(canonical)
            configs.append(merged)
    return configs


def _make_run_id(
    *,
    mode: str,
    preprocess: str,
    pca_components: int | None,
    model_name: str,
    sweep: bool,
    config_index: int,
) -> str:
    feat_tag = f"{preprocess}_k{pca_components}" if pca_components is not None else preprocess
    cfg_tag = f"sweep{config_index}" if sweep else "default"
    return f"{mode}__{feat_tag}__{model_name}__{cfg_tag}"


def _build_leaderboard(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = sorted(
        runs,
        key=lambda r: (
            -r["cv_oof"]["macro_f1"],
            -r["cv_oof"]["excl_neutral_macro_f1"],
            -r["cv_oof"]["accuracy"],
            r["run_id"],
        ),
    )
    return [
        {
            "rank": idx,
            "run_id": run["run_id"],
            "mode": run["mode"],
            "preprocess": run["preprocess"],
            "pca_components": run["pca_components"],
            "model_name": run["model_name"],
            "model_family": run["model_family"],
            "model_params": run["model_params"],
            "macro_f1": run["cv_oof"]["macro_f1"],
            "accuracy": run["cv_oof"]["accuracy"],
            "excl_neutral_macro_f1": run["cv_oof"]["excl_neutral_macro_f1"],
            "disgust_recall": run["cv_oof"]["disgust_recall"],
            "fear_recall": run["cv_oof"]["fear_recall"],
        }
        for idx, run in enumerate(ranked, start=1)
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark 6-family classical ML models across RAF-DB preprocessing "
            "modes, dimensionality reduction settings, and hyperparameter sweeps."
        )
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=None,
        help="Subset of registered models to benchmark (default: all 9 models).",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=tuple(MODEL_FAMILIES.keys()),
        default=None,
        help="Optional model family filter(s).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=VALID_MODES,
        default=["harmonized"],
        help="RAF-DB preprocessing mode(s) to evaluate.",
    )
    parser.add_argument(
        "--preprocess",
        nargs="+",
        choices=VALID_PREPROCESS,
        default=["l2"],
        help="Feature preprocessing pipeline(s) to ablate.",
    )
    parser.add_argument(
        "--pca-components",
        nargs="+",
        type=int,
        default=None,
        help="Positive component count(s) for pca/l2_pca/svd/l2_svd modes.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run each model's default hyperparameter sweep grid.",
    )
    parser.add_argument(
        "--params-json",
        type=str,
        default=None,
        help=(
            "Optional JSON object of hyperparameter overrides (either flat dict "
            "applied to all selected models or keyed by model name)."
        ),
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-head-val",
        action="store_true",
        help="Skip PyTorch head-split validation evaluation for faster sweeps.",
    )
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=None,
        help="Optional .npz archive path to save OOF probabilities for all runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.n_splits < 2:
        raise SystemExit("--n-splits must be at least 2")

    modes = _dedup_preserve_order(list(args.modes))
    preprocesses = _dedup_preserve_order(list(args.preprocess))
    models = _resolve_models(args.models, args.families)
    feature_settings = _expand_feature_settings(preprocesses, args.pca_components)
    global_overrides, per_model_overrides = _parse_params_override(args.params_json)

    project_root = args.project_root.resolve()
    output_path = (
        args.output
        if args.output is not None
        else project_root / "outputs" / "ml" / "benchmark_metrics.json"
    )

    oof_output_path: Path | None = None
    oof_rel: str | None = None
    if args.oof_output is not None:
        oof_output_path = args.oof_output
        if oof_output_path.suffix != ".npz":
            oof_output_path = oof_output_path.with_name(f"{oof_output_path.name}.npz")
        try:
            oof_rel = oof_output_path.resolve().relative_to(project_root).as_posix()
        except ValueError:
            oof_rel = oof_output_path.as_posix()

    runs: list[dict[str, Any]] = []
    oof_arrays: dict[str, np.ndarray] = {}
    class_names: list[str] = []

    for mode in modes:
        data = load_rafdb(
            mode=mode,
            project_root=project_root,
            include_fer2013=args.include_fer2013,
            include_affectnet=args.include_affectnet,
        )
        if not class_names:
            class_names = list(data.class_names)

        if oof_output_path is not None:
            oof_arrays[f"{mode}__train_indices"] = np.asarray(
                data.train_indices, dtype=np.int64
            )
            oof_arrays[f"{mode}__train_labels"] = data.train_labels
            if not args.skip_head_val:
                oof_arrays[f"{mode}__head_val_indices"] = np.asarray(
                    data.head_val_indices, dtype=np.int64
                )
                oof_arrays[f"{mode}__head_val_labels"] = data.full_train_labels[
                    np.asarray(data.head_val_indices)
                ]

        for preprocess, pca_components in feature_settings:
            for model_name in models:
                param_configs = _expand_model_param_configs(
                    model_name,
                    sweep=args.sweep,
                    global_overrides=global_overrides,
                    per_model_overrides=per_model_overrides,
                )
                for cfg_idx, model_params in enumerate(param_configs):
                    run_id = _make_run_id(
                        mode=mode,
                        preprocess=preprocess,
                        pca_components=pca_components,
                        model_name=model_name,
                        sweep=args.sweep,
                        config_index=cfg_idx,
                    )
                    config = EvalConfig(
                        model_name=model_name,
                        preprocess=preprocess,
                        seed=args.seed,
                        pca_components=pca_components,
                        model_params=model_params if model_params else None,
                    )
                    t0 = time.perf_counter()
                    cv = run_stratified_cv(
                        data.train_embeddings,
                        data.train_labels,
                        config=config,
                        auxiliary_datasets=data.auxiliary_datasets,
                        n_splits=args.n_splits,
                    )
                    head_val_metrics: dict[str, Any] | None = None
                    if not args.skip_head_val:
                        head_val = evaluate_head_validation(
                            data.full_train_embeddings,
                            data.full_train_labels,
                            data.head_train_indices,
                            data.head_val_indices,
                            config=config,
                            auxiliary_datasets=data.auxiliary_datasets,
                        )
                        head_val_metrics = head_val["metrics"]
                        if oof_output_path is not None:
                            oof_arrays[f"{run_id}__head_val_probs"] = head_val[
                                "probabilities"
                            ].astype(np.float32)

                    elapsed = time.perf_counter() - t0
                    if oof_output_path is not None:
                        oof_arrays[f"{run_id}__cv_oof_probs"] = cv[
                            "probabilities"
                        ].astype(np.float32)

                    runs.append(
                        {
                            "run_id": run_id,
                            "mode": mode,
                            "preprocess": preprocess,
                            "pca_components": pca_components,
                            "model_name": model_name,
                            "model_family": get_model_family(model_name),
                            "model_params": dict(model_params),
                            "train_rows_dedup": int(data.train_embeddings.shape[0]),
                            "test_rows_clean": int(data.test_embeddings.shape[0]),
                            "test_clean_used": False,
                            "cv_oof": cv["metrics"],
                            "head_validation": head_val_metrics,
                            "oof_probabilities_shape": list(cv["probabilities"].shape),
                            "elapsed_seconds": round(elapsed, 4),
                        }
                    )

    payload: dict[str, Any] = {
        "metadata": {
            "seed": args.seed,
            "n_splits": args.n_splits,
            "modes": modes,
            "models": models,
            "preprocess": preprocesses,
            "pca_components": (
                _dedup_preserve_order(list(args.pca_components))
                if args.pca_components is not None
                else None
            ),
            "sweep": bool(args.sweep),
            "include_fer2013": bool(args.include_fer2013),
            "include_affectnet": bool(args.include_affectnet),
            "include_head_val": not bool(args.skip_head_val),
            "test_clean_used": False,
            "class_names": class_names,
            "oof_probabilities_path": oof_rel,
            "num_runs": len(runs),
        },
        "runs": runs,
        "leaderboard": _build_leaderboard(runs),
    }

    if oof_output_path is not None:
        oof_output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(oof_output_path, **oof_arrays)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
