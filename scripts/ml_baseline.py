from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.ml.data import load_rafdb
from src.ml.evaluation import evaluate_head_validation, run_stratified_cv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark RAF-DB classical ML baselines")
    parser.add_argument("--mode", choices=("harmonized", "raw", "tightface", "degraded"), default="harmonized")
    parser.add_argument("--preprocess", choices=("l2", "l2_std", "l2_pca"), default="l2")
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")
    parser.add_argument("--output", default="outputs/ml/baseline_metrics.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.preprocess == "l2_pca" and args.pca_components is None:
        raise SystemExit("--pca-components is required when --preprocess l2_pca")

    data = load_rafdb(
        mode=args.mode,
        project_root=".",
        include_fer2013=args.include_fer2013,
        include_affectnet=args.include_affectnet,
    )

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
        },
        "models": {},
    }

    for model_name in ("logistic_regression", "shrinkage_lda"):
        cv = run_stratified_cv(
            data.train_embeddings,
            data.train_labels,
            model_name=model_name,
            preprocess=args.preprocess,
            seed=args.seed,
            pca_components=args.pca_components,
            auxiliary_embeddings=data.auxiliary_embeddings,
            auxiliary_labels=data.auxiliary_labels,
        )
        head_val = evaluate_head_validation(
            data.full_train_embeddings,
            data.full_train_labels,
            data.head_train_indices,
            data.head_val_indices,
            model_name=model_name,
            preprocess=args.preprocess,
            seed=args.seed,
            pca_components=args.pca_components,
            auxiliary_embeddings=data.auxiliary_embeddings,
            auxiliary_labels=data.auxiliary_labels,
        )
        results["models"][model_name] = {
            "cv_5fold_oof": cv["metrics"],
            "head_validation": head_val["metrics"],
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
