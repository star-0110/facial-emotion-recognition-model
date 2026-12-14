from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import VALID_MODES, load_rafdb
from src.ml.features import DIM_REDUCTION_PREPROCESS, VALID_PREPROCESS
from src.ml.imbalance import (
    ImbalanceConfig,
    VALID_OVERSAMPLERS,
    VALID_SAMPLERS,
    VALID_UNDERSAMPLERS,
    VALID_WEIGHTING_STRATEGIES,
    get_available_models,
    run_imbalance_cv,
)
from src.ml.postprocess import evaluate_oof_postprocess, parse_postprocess_spec


def _dedup_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _classify_arm(weighting: str, sampler: str) -> str:
    if weighting == "unweighted" and sampler == "none":
        return "baseline"
    if weighting != "unweighted" and sampler == "none":
        return "weighting"
    if weighting == "unweighted" and sampler in VALID_OVERSAMPLERS:
        return "oversampling"
    if weighting == "unweighted" and sampler in VALID_UNDERSAMPLERS:
        return "undersampling_hybrid"
    return "combined"


def _build_arms(
    weightings: list[str],
    oversamplers: list[str],
    undersamplers: list[str],
    samplers: list[str] | None,
    grid: bool,
) -> list[tuple[str, str]]:
    uniq_weightings = _dedup_preserve_order(weightings)
    requested_samplers = _dedup_preserve_order(
        list(oversamplers) + list(undersamplers) + (list(samplers) if samplers else [])
    )

    if grid:
        eff_samplers = requested_samplers or ["none"]
        return [(w, s) for w in uniq_weightings for s in eff_samplers]

    arms: list[tuple[str, str]] = [(w, "none") for w in uniq_weightings]
    for s in requested_samplers:
        if s == "none":
            pair = ("unweighted", "none")
        else:
            pair = ("unweighted", s)
        if pair not in arms:
            arms.append(pair)
    return arms


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    available_models = get_available_models()
    default_model = (
        "logistic_regression" if "logistic_regression" in available_models else available_models[0]
    )
    parser = argparse.ArgumentParser(
        description="Strictly in-fold class-imbalance & OOF post-processing study runner"
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--mode", choices=VALID_MODES, default="harmonized")
    parser.add_argument("--model", choices=available_models, default=default_model)
    parser.add_argument("--preprocess", choices=VALID_PREPROCESS, default="l2")
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")

    parser.add_argument(
        "--weightings",
        nargs="+",
        choices=VALID_WEIGHTING_STRATEGIES,
        default=["unweighted"],
    )
    parser.add_argument("--effective-beta", type=float, default=0.999)
    parser.add_argument(
        "--oversamplers",
        nargs="*",
        choices=VALID_OVERSAMPLERS,
        default=[],
    )
    parser.add_argument(
        "--undersamplers",
        nargs="*",
        choices=VALID_UNDERSAMPLERS,
        default=[],
    )
    parser.add_argument(
        "--samplers",
        nargs="*",
        choices=VALID_SAMPLERS,
        default=None,
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run full Cartesian product of --weightings x samplers instead of additive arms",
    )
    parser.add_argument("--k-neighbors", type=int, default=None)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--jitter-std", type=float, default=0.05)
    parser.add_argument("--no-l2-normalize-synthetic", action="store_true")

    parser.add_argument(
        "--postprocess",
        nargs="+",
        default=["none"],
        help=(
            "OOF post-processing methods to compare (e.g. none, temperature, platt, isotonic, "
            "prior_adjustment, logit_bias, temperature+logit_bias)"
        ),
    )
    parser.add_argument("--prior-tau", type=float, default=None)

    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--oof-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preprocess in DIM_REDUCTION_PREPROCESS and (
        args.pca_components is None or args.pca_components <= 0
    ):
        raise SystemExit(
            f"--pca-components must be a positive integer when --preprocess {args.preprocess}"
        )
    if args.n_splits < 2:
        raise SystemExit("--n-splits must be >= 2")

    postprocess_methods = _dedup_preserve_order(list(args.postprocess))
    for spec in postprocess_methods:
        try:
            parse_postprocess_spec(spec)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    project_root = args.project_root.resolve()
    output_path = (
        args.output
        if args.output is not None
        else project_root / "outputs" / "ml" / "imbalance_study.json"
    )
    oof_output_path = (
        args.oof_output
        if args.oof_output is not None
        else output_path.with_name(f"{output_path.stem}_oof_probs.npz")
    )
    if oof_output_path.suffix != ".npz":
        oof_output_path = oof_output_path.with_name(f"{oof_output_path.name}.npz")

    data = load_rafdb(
        mode=args.mode,
        project_root=project_root,
        include_fer2013=args.include_fer2013,
        include_affectnet=args.include_affectnet,
    )

    try:
        oof_rel = oof_output_path.resolve().relative_to(project_root).as_posix()
    except ValueError:
        oof_rel = oof_output_path.as_posix()

    arms = _build_arms(
        weightings=list(args.weightings),
        oversamplers=list(args.oversamplers),
        undersamplers=list(args.undersamplers),
        samplers=args.samplers,
        grid=args.grid,
    )

    oof_arrays: dict[str, np.ndarray] = {
        "train_indices": np.asarray(data.train_indices, dtype=np.int64),
        "train_labels": data.train_labels,
    }
    runs: list[dict[str, Any]] = []

    for weighting, sampler in arms:
        config = ImbalanceConfig(
            model_name=args.model,
            preprocess=args.preprocess,
            pca_components=args.pca_components,
            weighting=weighting,
            effective_beta=args.effective_beta,
            sampler=sampler,
            k_neighbors=args.k_neighbors,
            mixup_alpha=args.mixup_alpha,
            jitter_std=args.jitter_std,
            l2_normalize_synthetic=False if args.no_l2_normalize_synthetic else None,
            seed=args.seed,
        )
        cv = run_imbalance_cv(
            data.train_embeddings,
            data.train_labels,
            config=config,
            auxiliary_datasets=data.auxiliary_datasets,
            n_splits=args.n_splits,
        )
        arm_key = f"{weighting}__{sampler}"
        oof_arrays[f"{arm_key}__raw_oof_probs"] = cv["probabilities"].astype(np.float32)
        arm_category = _classify_arm(weighting, sampler)

        for pp_method in postprocess_methods:
            pp_res = evaluate_oof_postprocess(
                cv["probabilities"],
                data.train_labels,
                method=pp_method,
                fold_indices=cv["fold_indices"],
                tau=args.prior_tau,
            )
            pp_safe = pp_method.replace("+", "_")
            oof_arrays[f"{arm_key}__{pp_safe}__oof_probs"] = pp_res["probabilities"].astype(
                np.float32
            )
            runs.append(
                {
                    "run_id": f"{weighting}__{sampler}__{pp_method}",
                    "arm_category": arm_category,
                    "weighting": weighting,
                    "sampler": sampler,
                    "postprocess": pp_method,
                    "calibrator": pp_res["calibrator"],
                    "adjustment": pp_res["adjustment"],
                    "evaluation_mode": pp_res["evaluation_mode"],
                    "before": pp_res["before"],
                    "after": pp_res["after"],
                    "delta": pp_res["delta"],
                    "before_log_loss": pp_res["before_log_loss"],
                    "after_log_loss": pp_res["after_log_loss"],
                    "postprocess_params": pp_res["fitted_params"],
                    "fold_summaries": cv["fold_summaries"],
                }
            )

    best_run = max(runs, key=lambda r: r["after"]["macro_f1"])
    results: dict[str, Any] = {
        "metadata": {
            "seed": args.seed,
            "mode": args.mode,
            "model": args.model,
            "preprocess": args.preprocess,
            "pca_components": args.pca_components,
            "n_splits": args.n_splits,
            "effective_beta": args.effective_beta,
            "include_fer2013": args.include_fer2013,
            "include_affectnet": args.include_affectnet,
            "train_rows_dedup": int(data.train_embeddings.shape[0]),
            "test_rows_clean": int(data.test_embeddings.shape[0]),
            "test_clean_used": False,
            "class_names": list(data.class_names),
            "oof_probabilities_path": oof_rel,
        },
        "best_by_macro_f1": {
            "run_id": best_run["run_id"],
            "arm_category": best_run["arm_category"],
            "weighting": best_run["weighting"],
            "sampler": best_run["sampler"],
            "postprocess": best_run["postprocess"],
            "after_macro_f1": best_run["after"]["macro_f1"],
            "after_excl_neutral_macro_f1": best_run["after"]["excl_neutral_macro_f1"],
            "after_disgust_recall": best_run["after"]["disgust_recall"],
            "after_fear_recall": best_run["after"]["fear_recall"],
        },
        "runs": runs,
    }

    oof_output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof_output_path, **oof_arrays)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
