from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import VALID_MODES, load_rafdb
from src.ml.evaluation import EvalConfig, evaluate_head_validation, run_stratified_cv
from src.ml.features import VALID_PREPROCESS
from src.ml.models import VALID_MODELS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark RAF-DB classical ML baselines")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--mode", choices=VALID_MODES, default="harmonized")
    parser.add_argument("--preprocess", choices=VALID_PREPROCESS, default="l2")
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--oof-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preprocess == "l2_pca" and (args.pca_components is None or args.pca_components <= 0):
        raise SystemExit("--pca-components must be a positive integer when --preprocess l2_pca")

    project_root = args.project_root.resolve()
    output_path = (
        args.output
        if args.output is not None
        else project_root / "outputs" / "ml" / "baseline_metrics.json"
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

    results: dict[str, object] = {
        "metadata": {
            "seed": args.seed,
            "mode": args.mode,
            "preprocess": args.preprocess,
            "pca_components": args.pca_components,
            "include_fer2013": args.include_fer2013,
            "include_affectnet": args.include_affectnet,
            "train_rows_dedup": int(data.train_embeddings.shape[0]),
            "test_rows_clean": int(data.test_embeddings.shape[0]),
            "test_clean_used": False,
            "class_names": list(data.class_names),
            "oof_probabilities_path": oof_rel,
        },
        "models": {},
    }

    oof_arrays: dict[str, np.ndarray] = {
        "train_indices": np.asarray(data.train_indices, dtype=np.int64),
        "train_labels": data.train_labels,
        "head_val_indices": np.asarray(data.head_val_indices, dtype=np.int64),
        "head_val_labels": data.full_train_labels[np.asarray(data.head_val_indices)],
    }

    for model_name in VALID_MODELS:
        config = EvalConfig(
            model_name=model_name,
            preprocess=args.preprocess,
            seed=args.seed,
            pca_components=args.pca_components,
        )
        cv = run_stratified_cv(
            data.train_embeddings,
            data.train_labels,
            config=config,
            auxiliary_datasets=data.auxiliary_datasets,
        )
        head_val = evaluate_head_validation(
            data.full_train_embeddings,
            data.full_train_labels,
            data.head_train_indices,
            data.head_val_indices,
            config=config,
            auxiliary_datasets=data.auxiliary_datasets,
        )
        oof_arrays[f"{model_name}__cv_oof_probs"] = cv["probabilities"].astype(np.float32)
        oof_arrays[f"{model_name}__head_val_probs"] = head_val["probabilities"].astype(np.float32)
        results["models"][model_name] = {
            "cv_5fold_oof": cv["metrics"],
            "head_validation": head_val["metrics"],
            "oof_probabilities_shape": list(cv["probabilities"].shape),
            "head_val_probabilities_shape": list(head_val["probabilities"].shape),
        }

    oof_output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof_output_path, **oof_arrays)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
