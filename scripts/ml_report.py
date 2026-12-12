from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.reporting import generate_report


DEFAULT_INPUT_FILENAMES: dict[str, str] = {
    "mode_ablation": "benchmark_mode_ablation.json",
    "pca_ablation": "benchmark_6family_pca_ablation.json",
    "imbalance_study": "imbalance_study_harmonized.json",
    "train_summary": "train_summary.json",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a self-contained Classical ML vs Deep Learning benchmark report "
            "and headless diagnostic PNG plots from Slice 2-4 JSON artifacts."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root directory containing outputs/ml/ artifacts.",
    )
    parser.add_argument(
        "--mode-ablation",
        type=Path,
        default=None,
        help="Path to benchmark_mode_ablation.json (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--pca-ablation",
        type=Path,
        default=None,
        help="Path to benchmark_6family_pca_ablation.json (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--imbalance-study",
        type=Path,
        default=None,
        help="Path to imbalance_study_harmonized.json (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--train-summary",
        type=Path,
        default=None,
        help="Path to train_summary.json (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Output Markdown report path (default: <project-root>/outputs/ml/benchmark_report.md).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Directory for generated PNG figures (default: <project-root>/outputs/ml/figures).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write a lightweight JSON index of generated artifacts.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Output PNG resolution in DPI (default: 160).",
    )
    return parser.parse_args(argv)


def _resolve_optional_input(
    explicit_path: Path | None,
    default_dir: Path,
    default_filename: str,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path
    candidate = default_dir / default_filename
    return candidate if candidate.is_file() else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi <= 0:
        raise SystemExit("--dpi must be a positive integer")

    project_root = args.project_root.resolve()
    ml_dir = project_root / "outputs" / "ml"

    output_report = (
        args.output_report
        if args.output_report is not None
        else ml_dir / "benchmark_report.md"
    )
    figures_dir = (
        args.figures_dir
        if args.figures_dir is not None
        else ml_dir / "figures"
    )

    mode_path = _resolve_optional_input(
        args.mode_ablation, ml_dir, DEFAULT_INPUT_FILENAMES["mode_ablation"]
    )
    pca_path = _resolve_optional_input(
        args.pca_ablation, ml_dir, DEFAULT_INPUT_FILENAMES["pca_ablation"]
    )
    imb_path = _resolve_optional_input(
        args.imbalance_study, ml_dir, DEFAULT_INPUT_FILENAMES["imbalance_study"]
    )
    train_path = _resolve_optional_input(
        args.train_summary, ml_dir, DEFAULT_INPUT_FILENAMES["train_summary"]
    )

    try:
        summary = generate_report(
            output_report=output_report,
            figures_dir=figures_dir,
            mode_ablation=mode_path,
            pca_ablation=pca_path,
            imbalance_study=imb_path,
            train_summary=train_path,
            summary_json=args.summary_json,
            dpi=args.dpi,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error generating benchmark report: {exc}") from exc

    print(
        f"Generated benchmark report: {summary['report_path']} "
        f"({len(summary['figures'])} figures in {summary['figures_dir']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
