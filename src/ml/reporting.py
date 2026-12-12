from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import CLASS_NAMES  # noqa: E402


MODEL_FAMILY_LABELS: dict[str, str] = {
    "linear": "Linear",
    "kernel": "Kernel (RBF-SVM)",
    "discriminant": "Discriminant (LDA)",
    "instance_based": "Instance-Based (kNN)",
    "bagging_ensemble": "Bagging Trees",
    "boosting_ensemble": "Gradient Boosting",
}

IMBALANCE_CATEGORY_ORDER: tuple[str, ...] = (
    "baseline",
    "weighting",
    "oversampling",
    "undersampling_hybrid",
    "oof_postprocessing",
)

IMBALANCE_CATEGORY_LABELS: dict[str, str] = {
    "baseline": "Baseline (Unweighted)",
    "weighting": "Class Weighting",
    "oversampling": "Oversampling",
    "undersampling_hybrid": "Undersampling / Hybrid",
    "oof_postprocessing": "OOF Post-Processing",
}

MODE_ORDER: tuple[str, ...] = ("harmonized", "raw", "tightface", "degraded")
PREPROCESS_ORDER: tuple[str, ...] = ("raw", "l2", "l2_pca", "l2_svd")

DL_REFERENCE_BASELINES: dict[str, dict[str, Any]] = {
    "untuned_logreg_harmonized": {
        "key": "untuned_logreg_harmonized",
        "label": "Untuned LogReg (Harmonized)",
        "short_label": "Untuned LogReg",
        "track": "classical_baseline",
        "split": "RAF-DB full test (N=4,095)",
        "n_samples": 4095,
        "accuracy": 0.8222,
        "macro_f1": 0.6872,
        "excl_neutral_accuracy": None,
        "excl_neutral_macro_f1": None,
        "per_class_recall": {
            "anger": 0.8113,
            "disgust": 0.1852,
            "fear": 0.3857,
            "happiness": 0.9126,
            "neutral": 0.9899,
            "sadness": 0.6762,
            "surprise": 0.6514,
        },
        "disgust_recall": 0.1852,
        "fear_recall": 0.3857,
        "source": "outputs/phase3_report.md",
        "notes": "Full test split (N=4,095, includes near-duplicates); untuned default LogReg on harmonized embeddings.",
    },
    "stage1_pytorch_mlp_head": {
        "key": "stage1_pytorch_mlp_head",
        "label": "Stage-1 PyTorch MLP Head (Frozen DINOv3)",
        "short_label": "Stage-1 PyTorch MLP",
        "track": "dl_baseline",
        "split": "RAF-DB test_clean (N=3,625)",
        "n_samples": 3625,
        "accuracy": 0.8212,
        "macro_f1": 0.7175,
        "excl_neutral_accuracy": 0.7664,
        "excl_neutral_macro_f1": 0.6737,
        "per_class_recall": {
            "anger": 0.7906,
            "disgust": 0.3935,
            "fear": 0.5077,
            "happiness": 0.8864,
            "neutral": 0.9921,
            "sadness": 0.6604,
            "surprise": 0.7279,
        },
        "disgust_recall": 0.3935,
        "fear_recall": 0.5077,
        "source": "outputs/baseline/test_clean_baseline.txt",
        "notes": "Frozen DINOv3 ConvNeXt-Base embeddings; PyTorch MLP head (outputs/head/best.pt).",
    },
    "stage2_finetuned_convnext_rafdb": {
        "key": "stage2_finetuned_convnext_rafdb",
        "label": "Stage-2 Fine-Tuned ConvNeXt (RAF-DB)",
        "short_label": "Stage-2 ConvNeXt (RAF-DB)",
        "track": "dl_baseline",
        "split": "RAF-DB test_clean (N=3,625)",
        "n_samples": 3625,
        "accuracy": 0.8960,
        "macro_f1": 0.8298,
        "excl_neutral_accuracy": 0.8626,
        "excl_neutral_macro_f1": 0.8015,
        "per_class_recall": {
            "anger": 0.8691,
            "disgust": 0.7097,
            "fear": 0.5846,
            "happiness": 0.9138,
            "neutral": 1.0000,
            "sadness": 0.8438,
            "surprise": 0.8469,
        },
        "disgust_recall": 0.7097,
        "fear_recall": 0.5846,
        "source": "outputs/baseline/test_clean_baseline.txt",
        "notes": "End-to-end fine-tuned DINOv3 ConvNeXt-Base backbone on RAF-DB (outputs/finetuned/best.pt).",
    },
    "stage2_finetuned_convnext_multidataset": {
        "key": "stage2_finetuned_convnext_multidataset",
        "label": "Stage-2 Fine-Tuned ConvNeXt (Multi-Dataset + Logit Bias)",
        "short_label": "Stage-2 ConvNeXt (Multi-DS)",
        "track": "dl_baseline",
        "split": "RAF-DB test_clean (N=3,625)",
        "n_samples": 3625,
        "accuracy": 0.9117,
        "macro_f1": 0.8476,
        "excl_neutral_accuracy": None,
        "excl_neutral_macro_f1": None,
        "per_class_recall": None,
        "disgust_recall": None,
        "fear_recall": 0.6308,
        "source": "README.md",
        "notes": "Fine-tuned DINOv3 ConvNeXt-Base on RAF-DB + FER-2013 + AffectNet with tuned logit_bias (upper-bound DL reference).",
    },
}


def _read_mapping_source(
    source: Path | str | Mapping[str, Any] | None,
    *,
    name: str,
) -> dict[str, Any] | None:
    if source is None:
        return None
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} contains invalid JSON ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} JSON root must be an object")
    return parsed


def _validate_metric_block(
    block: Any,
    *,
    context: str,
    require_confusion_matrix: bool = False,
) -> dict[str, Any]:
    if not isinstance(block, Mapping):
        raise ValueError(f"{context} must be a mapping of metrics")
    required_floats = ("accuracy", "macro_f1", "excl_neutral_macro_f1")
    for key in required_floats:
        if key not in block or isinstance(block[key], bool) or not isinstance(block[key], (int, float)):
            raise ValueError(f"{context} missing numeric field {key!r}")

    per_class_raw = block.get("per_class_recall")
    if not isinstance(per_class_raw, Mapping):
        raise ValueError(f"{context} missing 'per_class_recall' mapping")
    per_class: dict[str, float] = {}
    for cls_name in CLASS_NAMES:
        if cls_name not in per_class_raw:
            raise ValueError(f"{context}.per_class_recall missing class {cls_name!r}")
        val = per_class_raw[cls_name]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{context}.per_class_recall[{cls_name!r}] must be numeric")
        per_class[cls_name] = float(val)

    excl_acc = block.get("excl_neutral_accuracy")
    if excl_acc is not None and (isinstance(excl_acc, bool) or not isinstance(excl_acc, (int, float))):
        raise ValueError(f"{context}.excl_neutral_accuracy must be numeric or None")

    raw_disgust = block.get("disgust_recall")
    if raw_disgust is None:
        disgust_recall = per_class["disgust"]
    elif isinstance(raw_disgust, bool) or not isinstance(raw_disgust, (int, float)):
        raise ValueError(f"{context}.disgust_recall must be numeric or None")
    else:
        disgust_recall = float(raw_disgust)

    raw_fear = block.get("fear_recall")
    if raw_fear is None:
        fear_recall = per_class["fear"]
    elif isinstance(raw_fear, bool) or not isinstance(raw_fear, (int, float)):
        raise ValueError(f"{context}.fear_recall must be numeric or None")
    else:
        fear_recall = float(raw_fear)

    cm = block.get("confusion_matrix")
    normalized_cm: list[list[int]] | None = None
    if cm is not None:
        if not isinstance(cm, list) or len(cm) != len(CLASS_NAMES):
            raise ValueError(
                f"{context}.confusion_matrix must be a {len(CLASS_NAMES)}x{len(CLASS_NAMES)} matrix"
            )
        normalized_cm = []
        for row in cm:
            if not isinstance(row, list) or len(row) != len(CLASS_NAMES):
                raise ValueError(
                    f"{context}.confusion_matrix rows must have length {len(CLASS_NAMES)}"
                )
            normalized_cm.append([int(v) for v in row])
    elif require_confusion_matrix:
        raise ValueError(f"{context} missing required 'confusion_matrix'")

    return {
        "accuracy": float(block["accuracy"]),
        "macro_f1": float(block["macro_f1"]),
        "excl_neutral_accuracy": float(excl_acc) if excl_acc is not None else None,
        "excl_neutral_macro_f1": float(block["excl_neutral_macro_f1"]),
        "per_class_recall": per_class,
        "disgust_recall": disgust_recall,
        "fear_recall": fear_recall,
        "confusion_matrix": normalized_cm,
    }


def _validate_calibration_block(block: Any, *, context: str) -> dict[str, Any] | None:
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"{context} must be a mapping")
    for key in ("n_bins", "ece", "mce", "bin_edges", "bin_counts", "bin_confidences", "bin_accuracies"):
        if key not in block:
            raise ValueError(f"{context} missing required field {key!r}")
    n_bins = int(block["n_bins"])
    edges = [float(v) for v in block["bin_edges"]]
    counts = [int(v) for v in block["bin_counts"]]
    confs = [None if v is None else float(v) for v in block["bin_confidences"]]
    accs = [None if v is None else float(v) for v in block["bin_accuracies"]]
    if len(edges) != n_bins + 1 or len(counts) != n_bins or len(confs) != n_bins or len(accs) != n_bins:
        raise ValueError(f"{context} bin arrays do not match n_bins={n_bins}")
    return {
        "n_bins": n_bins,
        "ece": float(block["ece"]),
        "mce": float(block["mce"]),
        "bin_edges": edges,
        "bin_counts": counts,
        "bin_confidences": confs,
        "bin_accuracies": accs,
    }


def _normalize_benchmark_runs(
    payload: Mapping[str, Any],
    *,
    name: str,
) -> dict[str, Any]:
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError(f"{name} must contain a non-empty 'runs' list")

    runs: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_runs):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{name}.runs[{idx}] must be an object")
        for req in ("mode", "model_name", "model_family", "preprocess", "cv_oof"):
            if req not in entry:
                raise ValueError(f"{name}.runs[{idx}] missing required field {req!r}")
        cv_oof = _validate_metric_block(entry["cv_oof"], context=f"{name}.runs[{idx}].cv_oof")
        head_val = (
            _validate_metric_block(
                entry["head_validation"],
                context=f"{name}.runs[{idx}].head_validation",
            )
            if entry.get("head_validation") is not None
            else None
        )
        runs.append(
            {
                "run_id": str(entry.get("run_id", f"run_{idx}")),
                "mode": str(entry["mode"]),
                "preprocess": str(entry["preprocess"]),
                "pca_components": (
                    int(entry["pca_components"])
                    if entry.get("pca_components") is not None
                    else None
                ),
                "model_name": str(entry["model_name"]),
                "model_family": str(entry["model_family"]),
                "model_params": dict(entry.get("model_params") or {}),
                "cv_oof": cv_oof,
                "head_validation": head_val,
                "elapsed_seconds": (
                    float(entry["elapsed_seconds"])
                    if entry.get("elapsed_seconds") is not None
                    else None
                ),
            }
        )

    runs_sorted = sorted(
        runs,
        key=lambda r: (
            r["cv_oof"]["macro_f1"],
            r["cv_oof"]["excl_neutral_macro_f1"],
            r["cv_oof"]["accuracy"],
        ),
        reverse=True,
    )
    modes = sorted(
        {r["mode"] for r in runs},
        key=lambda m: (MODE_ORDER.index(m) if m in MODE_ORDER else len(MODE_ORDER), m),
    )
    preprocesses = sorted(
        {r["preprocess"] for r in runs},
        key=lambda p: (
            PREPROCESS_ORDER.index(p) if p in PREPROCESS_ORDER else len(PREPROCESS_ORDER),
            p,
        ),
    )
    family_best: dict[str, dict[str, Any]] = {}
    for run in runs_sorted:
        family = run["model_family"]
        if family not in family_best:
            family_best[family] = run

    return {
        "metadata": dict(payload.get("metadata") or {}),
        "runs": runs,
        "leaderboard": runs_sorted,
        "modes": modes,
        "preprocesses": preprocesses,
        "family_best": family_best,
    }


def load_mode_ablation(
    source: Path | str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    payload = _read_mapping_source(source, name="mode_ablation")
    if payload is None:
        return None
    return _normalize_benchmark_runs(payload, name="mode_ablation")


def load_pca_ablation(
    source: Path | str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    payload = _read_mapping_source(source, name="pca_ablation")
    if payload is None:
        return None
    return _normalize_benchmark_runs(payload, name="pca_ablation")


def load_imbalance_study(
    source: Path | str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    payload = _read_mapping_source(source, name="imbalance_study")
    if payload is None:
        return None
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("imbalance_study must contain a non-empty 'runs' list")

    runs: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_runs):
        if not isinstance(entry, Mapping):
            raise ValueError(f"imbalance_study.runs[{idx}] must be an object")
        for req in ("run_id", "arm_category", "weighting", "sampler", "postprocess", "before", "after"):
            if req not in entry:
                raise ValueError(f"imbalance_study.runs[{idx}] missing required field {req!r}")
        before = _validate_metric_block(entry["before"], context=f"imbalance_study.runs[{idx}].before")
        after = _validate_metric_block(entry["after"], context=f"imbalance_study.runs[{idx}].after")
        raw_delta = entry.get("delta") or {}
        delta = {
            "macro_f1": float(raw_delta.get("macro_f1", after["macro_f1"] - before["macro_f1"])),
            "excl_neutral_macro_f1": float(
                raw_delta.get(
                    "excl_neutral_macro_f1",
                    after["excl_neutral_macro_f1"] - before["excl_neutral_macro_f1"],
                )
            ),
            "disgust_recall": float(
                raw_delta.get("disgust_recall", after["disgust_recall"] - before["disgust_recall"])
            ),
            "fear_recall": float(
                raw_delta.get("fear_recall", after["fear_recall"] - before["fear_recall"])
            ),
            "accuracy": float(raw_delta.get("accuracy", after["accuracy"] - before["accuracy"])),
        }
        arm_category = str(entry["arm_category"])
        postprocess = str(entry["postprocess"])
        report_category = (
            "oof_postprocessing"
            if arm_category == "baseline" and postprocess != "none"
            else arm_category
        )
        runs.append(
            {
                "run_id": str(entry["run_id"]),
                "arm_category": arm_category,
                "report_category": report_category,
                "weighting": str(entry["weighting"]),
                "sampler": str(entry["sampler"]),
                "postprocess": postprocess,
                "before": before,
                "after": after,
                "delta": delta,
                "before_log_loss": (
                    float(entry["before_log_loss"])
                    if entry.get("before_log_loss") is not None
                    else None
                ),
                "after_log_loss": (
                    float(entry["after_log_loss"])
                    if entry.get("after_log_loss") is not None
                    else None
                ),
            }
        )

    runs_sorted = sorted(
        runs,
        key=lambda r: (
            r["after"]["macro_f1"],
            r["after"]["excl_neutral_macro_f1"],
            r["after"]["accuracy"],
        ),
        reverse=True,
    )
    best_run = runs_sorted[0]
    best_by_macro_f1 = dict(payload.get("best_by_macro_f1") or {})
    if not best_by_macro_f1 or "run_id" not in best_by_macro_f1:
        best_by_macro_f1 = {
            "run_id": best_run["run_id"],
            "arm_category": best_run["arm_category"],
            "weighting": best_run["weighting"],
            "sampler": best_run["sampler"],
            "postprocess": best_run["postprocess"],
            "after_macro_f1": best_run["after"]["macro_f1"],
            "after_excl_neutral_macro_f1": best_run["after"]["excl_neutral_macro_f1"],
            "after_disgust_recall": best_run["after"]["disgust_recall"],
            "after_fear_recall": best_run["after"]["fear_recall"],
        }

    category_best: dict[str, dict[str, Any]] = {}
    for run in runs_sorted:
        cat = run["report_category"]
        if cat not in category_best:
            category_best[cat] = run

    return {
        "metadata": dict(payload.get("metadata") or {}),
        "runs": runs,
        "leaderboard": runs_sorted,
        "best_by_macro_f1": best_by_macro_f1,
        "category_best": category_best,
    }


def load_train_summary(
    source: Path | str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    payload = _read_mapping_source(source, name="train_summary")
    if payload is None:
        return None
    for req in ("metadata", "standalone_spec", "cv_comparison", "selection"):
        if req not in payload or not isinstance(payload[req], Mapping):
            raise ValueError(f"train_summary missing required object field {req!r}")

    cv_raw = payload["cv_comparison"]
    if not cv_raw:
        raise ValueError("train_summary.cv_comparison must not be empty")
    cv_comparison: dict[str, dict[str, Any]] = {}
    for key, cand in cv_raw.items():
        if not isinstance(cand, Mapping):
            raise ValueError(f"train_summary.cv_comparison[{key!r}] must be an object")
        cv_comparison[str(key)] = {
            "postprocess": str(cand.get("postprocess", "none")),
            "before": _validate_metric_block(
                cand.get("before"), context=f"train_summary.cv_comparison.{key}.before"
            ),
            "after": _validate_metric_block(
                cand.get("after"), context=f"train_summary.cv_comparison.{key}.after"
            ),
            "before_log_loss": (
                float(cand["before_log_loss"])
                if cand.get("before_log_loss") is not None
                else None
            ),
            "after_log_loss": (
                float(cand["after_log_loss"])
                if cand.get("after_log_loss") is not None
                else None
            ),
            "weights": list(cand["weights"]) if cand.get("weights") is not None else None,
            "calibration_reliability": _validate_calibration_block(
                cand.get("calibration_reliability"),
                context=f"train_summary.cv_comparison.{key}.calibration_reliability",
            ),
            "raw_calibration_reliability": _validate_calibration_block(
                cand.get("raw_calibration_reliability"),
                context=f"train_summary.cv_comparison.{key}.raw_calibration_reliability",
            ),
        }

    head_val_comparison: dict[str, dict[str, Any]] | None = None
    if payload.get("head_val_comparison") is not None:
        hv_raw = payload["head_val_comparison"]
        if not isinstance(hv_raw, Mapping):
            raise ValueError("train_summary.head_val_comparison must be an object")
        head_val_comparison = {}
        for key, cand in hv_raw.items():
            if not isinstance(cand, Mapping):
                raise ValueError(f"train_summary.head_val_comparison[{key!r}] must be an object")
            head_val_comparison[str(key)] = {
                "raw_metrics": _validate_metric_block(
                    cand.get("raw_metrics"),
                    context=f"train_summary.head_val_comparison.{key}.raw_metrics",
                ),
                "metrics": _validate_metric_block(
                    cand.get("metrics"),
                    context=f"train_summary.head_val_comparison.{key}.metrics",
                ),
                "raw_log_loss": (
                    float(cand["raw_log_loss"])
                    if cand.get("raw_log_loss") is not None
                    else None
                ),
                "log_loss": (
                    float(cand["log_loss"]) if cand.get("log_loss") is not None else None
                ),
                "calibration_reliability": _validate_calibration_block(
                    cand.get("calibration_reliability"),
                    context=f"train_summary.head_val_comparison.{key}.calibration_reliability",
                ),
            }

    test_clean_evaluation: dict[str, dict[str, Any]] | None = None
    if payload.get("test_clean_evaluation") is not None:
        tc_raw = payload["test_clean_evaluation"]
        if not isinstance(tc_raw, Mapping):
            raise ValueError("train_summary.test_clean_evaluation must be an object")
        test_clean_evaluation = {}
        for role, entry in tc_raw.items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"train_summary.test_clean_evaluation[{role!r}] must be an object")
            raw_extra = entry.get("raw_extra") or {}
            post_extra = entry.get("postprocessed_extra") or {}
            test_clean_evaluation[str(role)] = {
                "raw": _validate_metric_block(
                    entry.get("raw"), context=f"train_summary.test_clean_evaluation.{role}.raw"
                ),
                "raw_extra": {
                    "log_loss": (
                        float(raw_extra["log_loss"])
                        if raw_extra.get("log_loss") is not None
                        else None
                    ),
                    "calibration_reliability": _validate_calibration_block(
                        raw_extra.get("calibration_reliability"),
                        context=f"train_summary.test_clean_evaluation.{role}.raw_extra.calibration_reliability",
                    ),
                },
                "postprocessed": _validate_metric_block(
                    entry.get("postprocessed"),
                    context=f"train_summary.test_clean_evaluation.{role}.postprocessed",
                ),
                "postprocessed_extra": {
                    "log_loss": (
                        float(post_extra["log_loss"])
                        if post_extra.get("log_loss") is not None
                        else None
                    ),
                    "calibration_reliability": _validate_calibration_block(
                        post_extra.get("calibration_reliability"),
                        context=f"train_summary.test_clean_evaluation.{role}.postprocessed_extra.calibration_reliability",
                    ),
                },
            }

    return {
        "metadata": dict(payload["metadata"]),
        "standalone_spec": dict(payload["standalone_spec"]),
        "ensemble_base_specs": list(payload.get("ensemble_base_specs") or []),
        "cv_comparison": cv_comparison,
        "head_val_comparison": head_val_comparison,
        "selection": dict(payload["selection"]),
        "artifacts": dict(payload["artifacts"]) if isinstance(payload.get("artifacts"), Mapping) else None,
        "test_clean_evaluation": test_clean_evaluation,
    }


def _prepare_output_path(output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_model_comparison(
    entries: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    title: str = "Classical ML vs Deep Learning Baselines (7-Class & Excl-Neutral)",
    dpi: int = 160,
) -> Path:
    if not entries:
        raise ValueError("entries must be a non-empty sequence of model comparison records")

    out = _prepare_output_path(output_path)
    labels = [str(item["label"]) for item in entries]
    macro_f1 = [float(item["macro_f1"]) for item in entries]
    excl_f1 = [
        float(item["excl_neutral_macro_f1"])
        if item.get("excl_neutral_macro_f1") is not None
        else np.nan
        for item in entries
    ]
    accuracy = [float(item["accuracy"]) for item in entries]
    groups = [str(item.get("group", "classical_ml")) for item in entries]

    n = len(entries)
    y = np.arange(n, dtype=np.float64)
    bar_h = 0.26

    fig_h = max(4.8, 0.58 * n + 1.8)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    try:
        macro_colors = {
            "classical_ml": "#2563eb",
            "ensemble": "#059669",
            "classical_baseline": "#6b7280",
            "dl_baseline": "#d97706",
        }
        bar_colors = [macro_colors.get(g, "#2563eb") for g in groups]

        bars_f1 = ax.barh(
            y + bar_h,
            macro_f1,
            height=bar_h,
            color=bar_colors,
            edgecolor="white",
            linewidth=0.6,
            label="7-Class Macro-F1",
        )
        excl_plot = [0.0 if np.isnan(v) else v for v in excl_f1]
        bars_excl = ax.barh(
            y,
            excl_plot,
            height=bar_h,
            color="#0ea5e9",
            alpha=0.82,
            edgecolor="white",
            linewidth=0.6,
            label="Excl-Neutral Macro-F1",
        )
        bars_acc = ax.barh(
            y - bar_h,
            accuracy,
            height=bar_h,
            color="#94a3b8",
            alpha=0.78,
            edgecolor="white",
            linewidth=0.6,
            label="7-Class Accuracy",
        )

        for bar, val in zip(bars_f1, macro_f1):
            ax.text(
                val + 0.008,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=8,
                fontweight="bold",
                color="#111827",
            )
        for bar, val in zip(bars_excl, excl_f1):
            if np.isnan(val):
                ax.text(
                    0.01,
                    bar.get_y() + bar.get_height() / 2.0,
                    "n/a",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color="#64748b",
                    style="italic",
                )
            else:
                ax.text(
                    val + 0.008,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val:.3f}",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color="#0369a1",
                )
        for bar, val in zip(bars_acc, accuracy):
            ax.text(
                val + 0.008,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=7.5,
                color="#475569",
            )

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Score", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        _style_axis(ax)

        from matplotlib.patches import Patch

        legend_handles = [
            Patch(facecolor="#2563eb", label="7-Class Macro-F1 (Classical ML)"),
            Patch(facecolor="#059669", label="7-Class Macro-F1 (ML Ensemble)"),
            Patch(facecolor="#d97706", label="7-Class Macro-F1 (DL Baseline)"),
            Patch(facecolor="#6b7280", label="7-Class Macro-F1 (Untuned Baseline)"),
            Patch(facecolor="#0ea5e9", alpha=0.82, label="Excl-Neutral Macro-F1"),
            Patch(facecolor="#94a3b8", alpha=0.78, label="7-Class Accuracy"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=8,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
        )
        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def plot_confusion_matrix(
    confusion_matrix: Sequence[Sequence[int]],
    output_path: Path | str,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Row-Normalized Confusion Matrix",
    subtitle: str | None = None,
    dpi: int = 160,
) -> Path:
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    n_classes = len(class_names)
    if cm.ndim != 2 or cm.shape != (n_classes, n_classes):
        raise ValueError(
            f"confusion_matrix must have shape ({n_classes}, {n_classes}); got {cm.shape}"
        )

    out = _prepare_output_path(output_path)
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_cm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)

    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    try:
        im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row-Normalized Recall", fontsize=9)

        ticks = np.arange(n_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(c).capitalize() for c in class_names], rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels([str(c).capitalize() for c in class_names], fontsize=9)
        ax.set_xlabel("Predicted Emotion", fontsize=10, fontweight="bold")
        ax.set_ylabel("True Emotion", fontsize=10, fontweight="bold")

        full_title = f"{title}\n{subtitle}" if subtitle else title
        ax.set_title(full_title, fontsize=11.5, fontweight="bold", pad=12)

        for i in range(n_classes):
            for j in range(n_classes):
                pct = norm_cm[i, j] * 100.0
                count = int(cm[i, j])
                text_color = "white" if norm_cm[i, j] >= 0.52 else "#111827"
                ax.text(
                    j,
                    i,
                    f"{pct:.1f}%\n({count})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold" if i == j else "normal",
                    color=text_color,
                )

        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def plot_per_class_recall_heatmap(
    model_recalls: Mapping[str, Mapping[str, float]],
    output_path: Path | str,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    highlight_classes: Sequence[str] = ("disgust", "fear"),
    title: str = "Per-Class Recall Across Models & Strategies (Minority Classes Highlighted)",
    dpi: int = 160,
) -> Path:
    if not model_recalls:
        raise ValueError("model_recalls must be a non-empty mapping")

    out = _prepare_output_path(output_path)
    model_names = list(model_recalls.keys())
    ordered_classes = tuple(str(c) for c in class_names)
    matrix = np.zeros((len(model_names), len(ordered_classes)), dtype=np.float64)

    for r_idx, model_label in enumerate(model_names):
        rec_map = model_recalls[model_label]
        if not isinstance(rec_map, Mapping):
            raise ValueError(f"Recall map for {model_label!r} must be a mapping")
        for c_idx, cls_name in enumerate(ordered_classes):
            if cls_name not in rec_map:
                raise ValueError(
                    f"Recall map for {model_label!r} missing class {cls_name!r}"
                )
            matrix[r_idx, c_idx] = float(rec_map[cls_name])

    fig_h = max(4.2, 0.52 * len(model_names) + 2.0)
    fig, ax = plt.subplots(figsize=(10.2, fig_h))
    try:
        im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cbar.set_label("Per-Class Recall", fontsize=9)

        ax.set_xticks(np.arange(len(ordered_classes)))
        ax.set_yticks(np.arange(len(model_names)))
        highlight_set = set(highlight_classes)
        x_labels = [
            f"{c.capitalize()} *" if c in highlight_set else c.capitalize()
            for c in ordered_classes
        ]
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_yticklabels(model_names, fontsize=9)

        for tick_label, cls_name in zip(ax.get_xticklabels(), ordered_classes):
            if cls_name in highlight_set:
                tick_label.set_fontweight("bold")
                tick_label.set_color("#b91c1c")

        from matplotlib.patches import Rectangle

        for c_idx, cls_name in enumerate(ordered_classes):
            if cls_name in highlight_set:
                rect = Rectangle(
                    (c_idx - 0.5, -0.5),
                    1.0,
                    len(model_names),
                    fill=False,
                    edgecolor="#dc2626",
                    linewidth=2.0,
                    zorder=3,
                )
                ax.add_patch(rect)

        for r_idx in range(len(model_names)):
            for c_idx in range(len(ordered_classes)):
                val = matrix[r_idx, c_idx]
                text_color = "white" if val >= 0.58 else "#111827"
                ax.text(
                    c_idx,
                    r_idx,
                    f"{val * 100.0:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if ordered_classes[c_idx] in highlight_set else "normal",
                    color=text_color,
                )

        ax.set_xlabel("Emotion Class (* = Minority Focus)", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def plot_imbalance_comparison(
    imbalance_data: Mapping[str, Any],
    output_path: Path | str,
    *,
    title: str = "Class-Imbalance Mitigation Strategies: Macro-F1 vs Minority Recall Trade-Offs",
    dpi: int = 160,
) -> Path:
    category_best = imbalance_data.get("category_best")
    if not isinstance(category_best, Mapping) or not category_best:
        raise ValueError("imbalance_data must contain a non-empty 'category_best' mapping")

    ordered_cats = [c for c in IMBALANCE_CATEGORY_ORDER if c in category_best]
    for c in category_best:
        if c not in ordered_cats:
            ordered_cats.append(c)

    out = _prepare_output_path(output_path)
    labels = [IMBALANCE_CATEGORY_LABELS.get(c, c.replace("_", " ").title()) for c in ordered_cats]
    macro_f1 = [float(category_best[c]["after"]["macro_f1"]) for c in ordered_cats]
    excl_f1 = [float(category_best[c]["after"]["excl_neutral_macro_f1"]) for c in ordered_cats]
    disgust_rec = [float(category_best[c]["after"]["disgust_recall"]) for c in ordered_cats]
    fear_rec = [float(category_best[c]["after"]["fear_recall"]) for c in ordered_cats]

    x = np.arange(len(ordered_cats), dtype=np.float64)
    width = 0.34

    fig, (ax_f1, ax_rec) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    try:
        b1 = ax_f1.bar(x - width / 2, macro_f1, width, label="7-Class Macro-F1", color="#2563eb")
        b2 = ax_f1.bar(x + width / 2, excl_f1, width, label="Excl-Neutral Macro-F1", color="#0ea5e9")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_f1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.012,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        if "baseline" in category_best:
            base_f1 = float(category_best["baseline"]["after"]["macro_f1"])
            ax_f1.axhline(base_f1, linestyle="--", color="#64748b", linewidth=1.1, label="Baseline Macro-F1")
        ax_f1.set_xticks(x)
        ax_f1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax_f1.set_ylim(0.0, 1.0)
        ax_f1.set_ylabel("Macro-F1", fontsize=9.5, fontweight="bold")
        ax_f1.set_title("Overall & Excl-Neutral Macro-F1", fontsize=10.5, fontweight="bold")
        ax_f1.spines["top"].set_visible(False)
        ax_f1.spines["right"].set_visible(False)
        ax_f1.grid(axis="y", linestyle="--", alpha=0.3)
        ax_f1.set_axisbelow(True)
        ax_f1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

        r1 = ax_rec.bar(x - width / 2, disgust_rec, width, label="Disgust Recall", color="#dc2626")
        r2 = ax_rec.bar(x + width / 2, fear_rec, width, label="Fear Recall", color="#d97706")
        for bars in (r1, r2):
            for bar in bars:
                h = bar.get_height()
                ax_rec.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.012,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        if "baseline" in category_best:
            ax_rec.axhline(
                float(category_best["baseline"]["after"]["disgust_recall"]),
                linestyle="--",
                color="#991b1b",
                alpha=0.65,
                linewidth=1.0,
                label="Baseline Disgust",
            )
            ax_rec.axhline(
                float(category_best["baseline"]["after"]["fear_recall"]),
                linestyle=":",
                color="#92400e",
                alpha=0.75,
                linewidth=1.1,
                label="Baseline Fear",
            )
        ax_rec.set_xticks(x)
        ax_rec.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax_rec.set_ylim(0.0, 1.0)
        ax_rec.set_ylabel("Minority Class Recall", fontsize=9.5, fontweight="bold")
        ax_rec.set_title("Minority Recall Gains (Disgust & Fear)", fontsize=10.5, fontweight="bold")
        ax_rec.spines["top"].set_visible(False)
        ax_rec.spines["right"].set_visible(False)
        ax_rec.grid(axis="y", linestyle="--", alpha=0.3)
        ax_rec.set_axisbelow(True)
        ax_rec.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def plot_ablation_curves(
    output_path: Path | str,
    *,
    mode_ablation: Mapping[str, Any] | None = None,
    pca_ablation: Mapping[str, Any] | None = None,
    title: str = "Preprocessing Mode & Dimensionality Reduction Ablations (5-Fold CV OOF)",
    dpi: int = 160,
) -> Path:
    has_mode = bool(mode_ablation and mode_ablation.get("runs"))
    has_pca = bool(pca_ablation and pca_ablation.get("runs"))
    if not has_mode and not has_pca:
        raise ValueError("At least one of mode_ablation or pca_ablation with runs must be provided")

    out = _prepare_output_path(output_path)
    n_panels = int(has_mode) + int(has_pca)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 5.0))
    axes_list = [axes] if n_panels == 1 else list(axes)
    palette = ["#2563eb", "#059669", "#dc2626", "#d97706", "#7c3aed", "#0891b2", "#475569", "#db2777", "#65a30d"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]

    try:
        panel_idx = 0
        if has_mode and mode_ablation is not None:
            ax = axes_list[panel_idx]
            panel_idx += 1
            runs = mode_ablation["runs"]
            modes = list(mode_ablation.get("modes") or sorted({r["mode"] for r in runs}))
            models = sorted({r["model_name"] for r in runs})
            x = np.arange(len(modes), dtype=np.float64)

            for m_idx, model_name in enumerate(models):
                ys = []
                for mode in modes:
                    matching = [
                        r["cv_oof"]["macro_f1"]
                        for r in runs
                        if r["model_name"] == model_name and r["mode"] == mode
                    ]
                    ys.append(max(matching) if matching else np.nan)
                ax.plot(
                    x,
                    ys,
                    marker=markers[m_idx % len(markers)],
                    linewidth=2.0,
                    markersize=6,
                    color=palette[m_idx % len(palette)],
                    label=model_name,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(modes, fontsize=9)
            ax.set_ylabel("7-Class Macro-F1 (CV OOF)", fontsize=9.5, fontweight="bold")
            ax.set_xlabel("RAF-DB Preprocessing Mode", fontsize=9.5, fontweight="bold")
            ax.set_title("Preprocessing Mode Ablation", fontsize=10.5, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="best", fontsize=8, frameon=True, facecolor="white")

        if has_pca and pca_ablation is not None:
            ax = axes_list[panel_idx]
            runs = pca_ablation["runs"]
            prep_keys = sorted(
                {(r["preprocess"], r.get("pca_components")) for r in runs},
                key=lambda item: (
                    PREPROCESS_ORDER.index(item[0])
                    if item[0] in PREPROCESS_ORDER
                    else len(PREPROCESS_ORDER),
                    item[0],
                    -1 if item[1] is None else int(item[1]),
                ),
            )
            prep_labels = [
                f"{prep}\n(k={k})" if k is not None else prep for prep, k in prep_keys
            ]
            models = sorted({r["model_name"] for r in runs})
            x = np.arange(len(prep_keys), dtype=np.float64)

            for m_idx, model_name in enumerate(models):
                ys = []
                for prep, k in prep_keys:
                    matching = [
                        r["cv_oof"]["macro_f1"]
                        for r in runs
                        if r["model_name"] == model_name
                        and r["preprocess"] == prep
                        and r.get("pca_components") == k
                    ]
                    ys.append(max(matching) if matching else np.nan)
                if all(np.isnan(v) for v in ys):
                    continue
                ax.plot(
                    x,
                    ys,
                    marker=markers[m_idx % len(markers)],
                    linewidth=2.0,
                    markersize=6,
                    color=palette[m_idx % len(palette)],
                    label=model_name,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(prep_labels, fontsize=8.5)
            ax.set_ylabel("7-Class Macro-F1 (CV OOF)", fontsize=9.5, fontweight="bold")
            ax.set_xlabel("Feature Representation / Dim Reduction", fontsize=9.5, fontweight="bold")
            ax.set_title("Dimensionality Reduction Ablation", fontsize=10.5, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="best", fontsize=7.5, ncol=2 if len(models) > 5 else 1, frameon=True, facecolor="white")

        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def plot_calibration_reliability(
    reliability_series: Mapping[str, Mapping[str, Any]],
    output_path: Path | str,
    *,
    title: str = "Probability Calibration Reliability Diagram (Raw vs Post-Processed)",
    dpi: int = 160,
) -> Path:
    if not reliability_series:
        raise ValueError("reliability_series must be a non-empty mapping of label -> calibration dict")

    out = _prepare_output_path(output_path)
    palette = ["#dc2626", "#2563eb", "#d97706", "#059669", "#7c3aed", "#0891b2"]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, (ax_rel, ax_hist) = plt.subplots(
        2,
        1,
        figsize=(8.6, 7.2),
        gridspec_kw={"height_ratios": [3.0, 1.15]},
        sharex=True,
    )
    try:
        ax_rel.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="#64748b",
            linewidth=1.3,
            label="Perfect Calibration (y = x)",
        )

        annotation_lines: list[str] = []
        n_series = len(reliability_series)
        for idx, (label, cal_raw) in enumerate(reliability_series.items()):
            cal = _validate_calibration_block(cal_raw, context=f"reliability_series[{label!r}]")
            assert cal is not None
            confs: list[float] = []
            accs: list[float] = []
            for conf, acc, cnt in zip(cal["bin_confidences"], cal["bin_accuracies"], cal["bin_counts"]):
                if cnt > 0 and conf is not None and acc is not None:
                    confs.append(conf)
                    accs.append(acc)

            color = palette[idx % len(palette)]
            marker = markers[idx % len(markers)]
            linestyle = "--" if "raw" in label.lower() else "-"
            ax_rel.plot(
                confs,
                accs,
                marker=marker,
                linestyle=linestyle,
                linewidth=2.0,
                markersize=6.5,
                color=color,
                label=f"{label} (ECE={cal['ece']:.4f}, MCE={cal['mce']:.4f})",
            )
            annotation_lines.append(f"{label}: ECE={cal['ece']:.4f}, MCE={cal['mce']:.4f}")

            edges = np.asarray(cal["bin_edges"], dtype=np.float64)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = (edges[1] - edges[0]) * (0.78 / max(1, n_series))
            offset = (idx - (n_series - 1) / 2.0) * bin_w
            ax_hist.bar(
                centers + offset,
                cal["bin_counts"],
                width=bin_w,
                color=color,
                alpha=0.72,
                label=label,
            )

        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.02)
        ax_rel.set_ylabel("Empirical Accuracy", fontsize=10, fontweight="bold")
        ax_rel.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax_rel.spines["top"].set_visible(False)
        ax_rel.spines["right"].set_visible(False)
        ax_rel.grid(True, linestyle="--", alpha=0.3)
        ax_rel.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

        ax_rel.text(
            0.98,
            0.04,
            "\n".join(annotation_lines),
            transform=ax_rel.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

        ax_hist.set_xlabel("Mean Predicted Confidence", fontsize=10, fontweight="bold")
        ax_hist.set_ylabel("Count", fontsize=9.5, fontweight="bold")
        ax_hist.spines["top"].set_visible(False)
        ax_hist.spines["right"].set_visible(False)
        ax_hist.grid(axis="y", linestyle="--", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_split_count(value: Any) -> str | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    count = int(value)
    return f"N={count:,}" if count > 0 else None


def _rel_link(target: Path, report_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), report_dir.resolve())).as_posix()


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]], alignments: Sequence[str] | None = None) -> str:
    if alignments is None:
        alignments = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _select_calibration_series(
    train_data: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], str]:
    tc = train_data.get("test_clean_evaluation")
    series: dict[str, dict[str, Any]] = {}
    if isinstance(tc, Mapping):
        for role, label_prefix in (("standalone", "Standalone"), ("ensemble", "Ensemble")):
            entry = tc.get(role)
            if not isinstance(entry, Mapping):
                continue
            raw_cal = (entry.get("raw_extra") or {}).get("calibration_reliability")
            post_cal = (entry.get("postprocessed_extra") or {}).get("calibration_reliability")
            if raw_cal is not None:
                series[f"{label_prefix} Raw (test_clean)"] = raw_cal
            if post_cal is not None:
                series[f"{label_prefix} Post-Processed (test_clean)"] = post_cal
        if series:
            return series, "test_clean"

    cv = train_data.get("cv_comparison") or {}
    winning_ens = str(train_data["selection"].get("winning_ensemble", "oof_stacking_ensemble"))
    for key, label_prefix in (("standalone", "Standalone"), (winning_ens, "Winning Ensemble")):
        cand = cv.get(key)
        if not isinstance(cand, Mapping):
            continue
        if cand.get("raw_calibration_reliability") is not None:
            series[f"{label_prefix} Raw (CV OOF)"] = cand["raw_calibration_reliability"]
        if cand.get("calibration_reliability") is not None:
            series[f"{label_prefix} Post-Processed (CV OOF)"] = cand["calibration_reliability"]
    return series, "CV OOF"


def generate_report(
    *,
    output_report: Path | str,
    figures_dir: Path | str,
    mode_ablation: Path | str | Mapping[str, Any] | None = None,
    pca_ablation: Path | str | Mapping[str, Any] | None = None,
    imbalance_study: Path | str | Mapping[str, Any] | None = None,
    train_summary: Path | str | Mapping[str, Any] | None = None,
    dl_baselines: Mapping[str, Mapping[str, Any]] | None = None,
    summary_json: Path | str | None = None,
    dpi: int = 160,
) -> dict[str, Any]:
    report_path = Path(output_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mode_data = load_mode_ablation(mode_ablation)
    pca_data = load_pca_ablation(pca_ablation)
    imb_data = load_imbalance_study(imbalance_study)
    train_data = load_train_summary(train_summary)
    baselines = dict(DL_REFERENCE_BASELINES if dl_baselines is None else dl_baselines)

    train_meta = train_data.get("metadata", {}) if train_data is not None else {}
    imb_meta = imb_data.get("metadata", {}) if imb_data is not None else {}
    train_n_label = _fmt_split_count(
        train_meta.get("train_rows_dedup", imb_meta.get("train_rows_dedup"))
    )
    head_val_n_label = _fmt_split_count(train_meta.get("head_val_rows"))
    test_n_label = _fmt_split_count(
        train_meta.get("test_rows_clean", imb_meta.get("test_rows_clean"))
    )
    train_n_code = f" (`{train_n_label}`)" if train_n_label else ""
    test_n_code = f" (`{test_n_label}`)" if test_n_label else ""
    test_n_paren = f" ({test_n_label})" if test_n_label else ""
    head_val_n_paren = f" ({head_val_n_label})" if head_val_n_label else ""

    figures: dict[str, dict[str, str]] = {}

    def _register_figure(key: str, path: Path) -> str:
        rel = _rel_link(path, report_path.parent)
        figures[key] = {"path": str(path), "relative_link": rel}
        return rel

    # 1. Build unified model comparison entries (classical ML families + ensembles + DL baselines)
    comparison_entries: list[dict[str, Any]] = []
    comparison_table_rows: list[list[str]] = []

    if train_data is not None:
        tc = train_data.get("test_clean_evaluation")
        winning_standalone = str(train_data["selection"].get("winning_standalone", "standalone"))
        winning_ensemble = str(train_data["selection"].get("winning_ensemble", "ensemble"))
        if tc is not None:
            if "ensemble" in tc:
                m = tc["ensemble"]["postprocessed"]
                label = f"{winning_ensemble} (Post, test_clean)"
                comparison_entries.append(
                    {
                        "label": label,
                        "macro_f1": m["macro_f1"],
                        "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                        "accuracy": m["accuracy"],
                        "group": "ensemble",
                    }
                )
                comparison_table_rows.append(
                    [
                        f"**{winning_ensemble}** (Post-Processed)",
                        "ML Ensemble",
                        f"RAF-DB `test_clean`{test_n_paren}",
                        _fmt_float(m["accuracy"]),
                        f"**{_fmt_float(m['macro_f1'])}**",
                        _fmt_float(m["excl_neutral_accuracy"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                    ]
                )
            if "standalone" in tc:
                m = tc["standalone"]["postprocessed"]
                label = f"{winning_standalone} (Post, test_clean)"
                comparison_entries.append(
                    {
                        "label": label,
                        "macro_f1": m["macro_f1"],
                        "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                        "accuracy": m["accuracy"],
                        "group": "classical_ml",
                    }
                )
                comparison_table_rows.append(
                    [
                        f"**{winning_standalone}** (Post-Processed)",
                        "Classical ML Winner",
                        f"RAF-DB `test_clean`{test_n_paren}",
                        _fmt_float(m["accuracy"]),
                        f"**{_fmt_float(m['macro_f1'])}**",
                        _fmt_float(m["excl_neutral_accuracy"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                    ]
                )
        else:
            cv_cmp = train_data["cv_comparison"]
            if winning_ensemble in cv_cmp:
                m = cv_cmp[winning_ensemble]["after"]
                comparison_entries.append(
                    {
                        "label": f"{winning_ensemble} (Post, CV OOF)",
                        "macro_f1": m["macro_f1"],
                        "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                        "accuracy": m["accuracy"],
                        "group": "ensemble",
                    }
                )
                comparison_table_rows.append(
                    [
                        f"**{winning_ensemble}** (Post-Processed)",
                        "ML Ensemble",
                        "5-Fold CV OOF",
                        _fmt_float(m["accuracy"]),
                        f"**{_fmt_float(m['macro_f1'])}**",
                        _fmt_float(m["excl_neutral_accuracy"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                    ]
                )
            if "standalone" in cv_cmp:
                m = cv_cmp["standalone"]["after"]
                comparison_entries.append(
                    {
                        "label": f"{winning_standalone} (Post, CV OOF)",
                        "macro_f1": m["macro_f1"],
                        "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                        "accuracy": m["accuracy"],
                        "group": "classical_ml",
                    }
                )
                comparison_table_rows.append(
                    [
                        f"**{winning_standalone}** (Post-Processed)",
                        "Classical ML Winner",
                        "5-Fold CV OOF",
                        _fmt_float(m["accuracy"]),
                        f"**{_fmt_float(m['macro_f1'])}**",
                        _fmt_float(m["excl_neutral_accuracy"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                    ]
                )

    if pca_data is not None:
        for family, run in pca_data["family_best"].items():
            m = run["cv_oof"]
            fam_label = MODEL_FAMILY_LABELS.get(family, family)
            comparison_entries.append(
                {
                    "label": f"{run['model_name']} [{fam_label}] (CV OOF)",
                    "macro_f1": m["macro_f1"],
                    "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                    "accuracy": m["accuracy"],
                    "group": "classical_ml",
                }
            )
            comparison_table_rows.append(
                [
                    f"`{run['model_name']}` ({run['preprocess']})",
                    f"{fam_label} (`{family}`)",
                    "5-Fold CV OOF",
                    _fmt_float(m["accuracy"]),
                    _fmt_float(m["macro_f1"]),
                    _fmt_float(m["excl_neutral_accuracy"]),
                    _fmt_float(m["excl_neutral_macro_f1"]),
                    _fmt_float(m["disgust_recall"]),
                    _fmt_float(m["fear_recall"]),
                ]
            )
    elif mode_data is not None:
        for family, run in mode_data["family_best"].items():
            m = run["cv_oof"]
            fam_label = MODEL_FAMILY_LABELS.get(family, family)
            comparison_entries.append(
                {
                    "label": f"{run['model_name']} [{run['mode']}] (CV OOF)",
                    "macro_f1": m["macro_f1"],
                    "excl_neutral_macro_f1": m["excl_neutral_macro_f1"],
                    "accuracy": m["accuracy"],
                    "group": "classical_ml",
                }
            )
            comparison_table_rows.append(
                [
                    f"`{run['model_name']}` ({run['mode']})",
                    f"{fam_label} (`{family}`)",
                    "5-Fold CV OOF",
                    _fmt_float(m["accuracy"]),
                    _fmt_float(m["macro_f1"]),
                    _fmt_float(m["excl_neutral_accuracy"]),
                    _fmt_float(m["excl_neutral_macro_f1"]),
                    _fmt_float(m["disgust_recall"]),
                    _fmt_float(m["fear_recall"]),
                ]
            )

    for b_key, base in baselines.items():
        comparison_entries.append(
            {
                "label": f"{base['short_label']} ({base['split']})",
                "macro_f1": base["macro_f1"],
                "excl_neutral_macro_f1": base.get("excl_neutral_macro_f1"),
                "accuracy": base["accuracy"],
                "group": base.get("track", "dl_baseline"),
            }
        )
        comparison_table_rows.append(
            [
                str(base["label"]),
                "DL Reference" if base.get("track") == "dl_baseline" else "Recorded Baseline",
                str(base["split"]),
                _fmt_float(base["accuracy"]),
                _fmt_float(base["macro_f1"]),
                _fmt_float(base.get("excl_neutral_accuracy")),
                _fmt_float(base.get("excl_neutral_macro_f1")),
                _fmt_float(base.get("disgust_recall")),
                _fmt_float(base.get("fear_recall")),
            ]
        )

    if comparison_entries:
        comparison_entries_sorted = sorted(
            comparison_entries, key=lambda item: float(item["macro_f1"]), reverse=True
        )
        _register_figure(
            "model_comparison",
            plot_model_comparison(
                comparison_entries_sorted,
                fig_dir / "model_comparison.png",
                dpi=dpi,
            ),
        )

    # 2. Confusion Matrices (prefer test_clean post-processed; fallback to CV OOF)
    if train_data is not None:
        tc = train_data.get("test_clean_evaluation")
        winning_standalone = str(train_data["selection"].get("winning_standalone", "standalone"))
        winning_ensemble = str(train_data["selection"].get("winning_ensemble", "ensemble"))
        if tc is not None:
            if "standalone" in tc and tc["standalone"]["postprocessed"].get("confusion_matrix"):
                m = tc["standalone"]["postprocessed"]
                _register_figure(
                    "confusion_matrix_standalone",
                    plot_confusion_matrix(
                        m["confusion_matrix"],
                        fig_dir / "confusion_matrix_standalone.png",
                        class_names=CLASS_NAMES,
                        title=f"Standalone Winner: {winning_standalone} (test_clean, Post-Processed)",
                        subtitle=f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Excl-Neu F1={m['excl_neutral_macro_f1']:.4f}",
                        dpi=dpi,
                    ),
                )
            if "ensemble" in tc and tc["ensemble"]["postprocessed"].get("confusion_matrix"):
                m = tc["ensemble"]["postprocessed"]
                _register_figure(
                    "confusion_matrix_ensemble",
                    plot_confusion_matrix(
                        m["confusion_matrix"],
                        fig_dir / "confusion_matrix_ensemble.png",
                        class_names=CLASS_NAMES,
                        title=f"Winning Ensemble: {winning_ensemble} (test_clean, Post-Processed)",
                        subtitle=f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Excl-Neu F1={m['excl_neutral_macro_f1']:.4f}",
                        dpi=dpi,
                    ),
                )
        else:
            cv_cmp = train_data["cv_comparison"]
            if "standalone" in cv_cmp and cv_cmp["standalone"]["after"].get("confusion_matrix"):
                m = cv_cmp["standalone"]["after"]
                _register_figure(
                    "confusion_matrix_standalone",
                    plot_confusion_matrix(
                        m["confusion_matrix"],
                        fig_dir / "confusion_matrix_standalone.png",
                        class_names=CLASS_NAMES,
                        title=f"Standalone Winner: {winning_standalone} (5-Fold CV OOF, Post-Processed)",
                        subtitle=f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Excl-Neu F1={m['excl_neutral_macro_f1']:.4f}",
                        dpi=dpi,
                    ),
                )
            if winning_ensemble in cv_cmp and cv_cmp[winning_ensemble]["after"].get("confusion_matrix"):
                m = cv_cmp[winning_ensemble]["after"]
                _register_figure(
                    "confusion_matrix_ensemble",
                    plot_confusion_matrix(
                        m["confusion_matrix"],
                        fig_dir / "confusion_matrix_ensemble.png",
                        class_names=CLASS_NAMES,
                        title=f"Winning Ensemble: {winning_ensemble} (5-Fold CV OOF, Post-Processed)",
                        subtitle=f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Excl-Neu F1={m['excl_neutral_macro_f1']:.4f}",
                        dpi=dpi,
                    ),
                )
    elif pca_data is not None and pca_data["leaderboard"][0]["cv_oof"].get("confusion_matrix"):
        top = pca_data["leaderboard"][0]
        m = top["cv_oof"]
        _register_figure(
            "confusion_matrix_standalone",
            plot_confusion_matrix(
                m["confusion_matrix"],
                fig_dir / "confusion_matrix_standalone.png",
                class_names=CLASS_NAMES,
                title=f"Top Benchmark Model: {top['model_name']} ({top['preprocess']}, CV OOF)",
                subtitle=f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Excl-Neu F1={m['excl_neutral_macro_f1']:.4f}",
                dpi=dpi,
            ),
        )

    # 3. Per-Class Recall Heatmap
    recall_rows: dict[str, dict[str, float]] = {}
    for base in baselines.values():
        if base.get("per_class_recall") is not None:
            recall_rows[f"{base['short_label']} ({base['split']})"] = base["per_class_recall"]
    if pca_data is not None:
        for family, run in pca_data["family_best"].items():
            recall_rows[f"{run['model_name']} [{family}] (CV)"] = run["cv_oof"]["per_class_recall"]
    if imb_data is not None:
        best_imb = imb_data["leaderboard"][0]
        recall_rows[f"Imbalance Best: {best_imb['run_id']} (CV)"] = best_imb["after"]["per_class_recall"]
    if train_data is not None:
        tc = train_data.get("test_clean_evaluation")
        winning_standalone = str(train_data["selection"].get("winning_standalone", "standalone"))
        winning_ensemble = str(train_data["selection"].get("winning_ensemble", "ensemble"))
        if tc is not None:
            if "standalone" in tc:
                recall_rows[f"{winning_standalone} (Post, test_clean)"] = tc["standalone"][
                    "postprocessed"
                ]["per_class_recall"]
            if "ensemble" in tc:
                recall_rows[f"{winning_ensemble} (Post, test_clean)"] = tc["ensemble"][
                    "postprocessed"
                ]["per_class_recall"]
        else:
            cv_cmp = train_data["cv_comparison"]
            if "standalone" in cv_cmp:
                recall_rows[f"{winning_standalone} (Post, CV OOF)"] = cv_cmp["standalone"]["after"][
                    "per_class_recall"
                ]
            if winning_ensemble in cv_cmp:
                recall_rows[f"{winning_ensemble} (Post, CV OOF)"] = cv_cmp[winning_ensemble][
                    "after"
                ]["per_class_recall"]

    if recall_rows:
        _register_figure(
            "per_class_recall_heatmap",
            plot_per_class_recall_heatmap(
                recall_rows,
                fig_dir / "per_class_recall_heatmap.png",
                class_names=CLASS_NAMES,
                dpi=dpi,
            ),
        )

    # 4. Imbalance Comparison Plot
    if imb_data is not None:
        _register_figure(
            "imbalance_comparison",
            plot_imbalance_comparison(
                imb_data,
                fig_dir / "imbalance_comparison.png",
                dpi=dpi,
            ),
        )

    # 5. Preprocessing Mode & Dimensionality Reduction Ablation Plot
    if mode_data is not None or pca_data is not None:
        _register_figure(
            "ablation_curves",
            plot_ablation_curves(
                fig_dir / "ablation_curves.png",
                mode_ablation=mode_data,
                pca_ablation=pca_data,
                dpi=dpi,
            ),
        )

    # 6. Calibration Reliability Diagram
    cal_series: dict[str, dict[str, Any]] = {}
    cal_split_label = ""
    if train_data is not None:
        cal_series, cal_split_label = _select_calibration_series(train_data)
        if cal_series:
            _register_figure(
                "calibration_reliability",
                plot_calibration_reliability(
                    cal_series,
                    fig_dir / "calibration_reliability.png",
                    title=f"Probability Calibration Reliability Diagram ({cal_split_label})",
                    dpi=dpi,
                ),
            )

    # Build Markdown Report
    sections: list[str] = []
    sections.append("# Classical ML vs Deep Learning Benchmark Report (RAF-DB on DINOv3 Embeddings)")
    sections.append(
        "> **Evaluation Protocol Note:** Classical ML hyperparameter tuning, feature transforms, "
        "class-imbalance resampling, ensembling, and OOF post-processing are fit strictly within "
        f"deduplicated RAF-DB training folds{train_n_code}, with zero leakage from held-out "
        f"`test_clean`{test_n_code}. Reference baselines clearly annotate their evaluation split sizes."
    )

    # Executive Summary
    exec_bullets: list[str] = []
    stage1_f1 = baselines.get("stage1_pytorch_mlp_head", {}).get("macro_f1")
    stage2_f1 = baselines.get("stage2_finetuned_convnext_rafdb", {}).get("macro_f1")
    logreg_f1 = baselines.get("untuned_logreg_harmonized", {}).get("macro_f1")

    if pca_data is not None:
        top_bench = pca_data["leaderboard"][0]
        exec_bullets.append(
            f"- **Top 6-Family Benchmark Standalone (CV OOF):** `{top_bench['model_name']}` "
            f"(`{top_bench['model_family']}`, preprocess=`{top_bench['preprocess']}`) achieved "
            f"**Macro-F1 {top_bench['cv_oof']['macro_f1']:.4f}** "
            f"(Excl-Neutral Macro-F1 {top_bench['cv_oof']['excl_neutral_macro_f1']:.4f}, "
            f"Disgust recall {top_bench['cv_oof']['disgust_recall']:.4f}, "
            f"Fear recall {top_bench['cv_oof']['fear_recall']:.4f})."
        )
    if imb_data is not None:
        best_imb = imb_data["best_by_macro_f1"]
        exec_bullets.append(
            f"- **Best Class-Imbalance Strategy (CV OOF):** `{best_imb['run_id']}` "
            f"(`{best_imb['arm_category']}`, weighting=`{best_imb['weighting']}`, "
            f"sampler=`{best_imb['sampler']}`, postprocess=`{best_imb['postprocess']}`) reached "
            f"**Macro-F1 {best_imb['after_macro_f1']:.4f}** "
            f"(Disgust recall {best_imb['after_disgust_recall']:.4f}, "
            f"Fear recall {best_imb['after_fear_recall']:.4f})."
        )
    if train_data is not None:
        sel = train_data["selection"]
        tc = train_data.get("test_clean_evaluation")
        if tc is not None and "ensemble" in tc and "standalone" in tc:
            ens_m = tc["ensemble"]["postprocessed"]
            std_m = tc["standalone"]["postprocessed"]
            delta_s1 = (
                f" ({ens_m['macro_f1'] - float(stage1_f1):+.4f} vs Stage-1 PyTorch MLP head)"
                if stage1_f1 is not None
                else ""
            )
            delta_s2 = (
                f", {ens_m['macro_f1'] - float(stage2_f1):+.4f} vs Stage-2 RAF-DB ConvNeXt"
                if stage2_f1 is not None
                else ""
            )
            exec_bullets.append(
                f"- **Winning Ensemble on Held-Out `test_clean`{test_n_code}:** `{sel['winning_ensemble']}` "
                f"post-processed achieved **Acc {ens_m['accuracy']:.4f}**, **Macro-F1 {ens_m['macro_f1']:.4f}**"
                f"{delta_s1}{delta_s2} "
                f"(Excl-Neutral Macro-F1 {ens_m['excl_neutral_macro_f1']:.4f}, "
                f"Disgust recall {ens_m['disgust_recall']:.4f}, Fear recall {ens_m['fear_recall']:.4f})."
            )
            exec_bullets.append(
                f"- **Winning Standalone on Held-Out `test_clean`{test_n_code}:** `{sel['winning_standalone']}` "
                f"post-processed achieved **Acc {std_m['accuracy']:.4f}**, **Macro-F1 {std_m['macro_f1']:.4f}** "
                f"(Excl-Neutral Macro-F1 {std_m['excl_neutral_macro_f1']:.4f}, "
                f"Disgust recall {std_m['disgust_recall']:.4f}, Fear recall {std_m['fear_recall']:.4f})."
            )
        else:
            exec_bullets.append(
                f"- **CV OOF Winners (No Held-Out `test_clean` Run Yet):** Standalone `{sel['winning_standalone']}` "
                f"(CV Macro-F1 {sel['winning_standalone_cv_macro_f1']:.4f}) and Ensemble "
                f"`{sel['winning_ensemble']}` (CV Macro-F1 {sel['winning_ensemble_cv_macro_f1']:.4f})."
            )
    if logreg_f1 is not None and stage1_f1 is not None and stage2_f1 is not None:
        logreg_split = baselines["untuned_logreg_harmonized"].get("split", "full test")
        stage1_split = baselines["stage1_pytorch_mlp_head"].get("split", "test_clean")
        stage2_split = baselines["stage2_finetuned_convnext_rafdb"].get("split", "test_clean")
        exec_bullets.append(
            f"- **Recorded Reference Anchors:** Untuned LogReg Macro-F1 `{float(logreg_f1):.4f}` ({logreg_split}), "
            f"Stage-1 Frozen PyTorch MLP Macro-F1 `{float(stage1_f1):.4f}` ({stage1_split}), "
            f"Stage-2 Fine-Tuned ConvNeXt Macro-F1 `{float(stage2_f1):.4f}` ({stage2_split}) "
            f"to `{baselines.get('stage2_finetuned_convnext_multidataset', {}).get('macro_f1', 0.8476):.4f}` (Multi-Dataset)."
        )

    sections.append("## 1. Executive Summary\n\n" + "\n".join(exec_bullets))

    # Section 2: Unified Classical ML vs DL Baselines Comparison
    comp_section = ["## 2. Classical ML vs Deep Learning Baselines"]
    comp_section.append(
        _md_table(
            [
                "Model / System",
                "Family / Track",
                "Eval Split",
                "7-Class Acc",
                "7-Class Macro-F1",
                "Excl-Neutral Acc",
                "Excl-Neutral Macro-F1",
                "Disgust Recall",
                "Fear Recall",
            ],
            comparison_table_rows,
            [":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    if "model_comparison" in figures:
        comp_section.append(
            f"\n![Classical ML vs DL Baselines Comparison]({figures['model_comparison']['relative_link']})"
        )
    sections.append("\n\n".join(comp_section))

    # Section 3: 6-Family Model & Dimensionality Reduction Benchmark
    if pca_data is not None:
        fam_rows = []
        for run in pca_data["leaderboard"]:
            m = run["cv_oof"]
            pca_k = "—" if run["pca_components"] is None else str(run["pca_components"])
            fam_rows.append(
                [
                    f"`{run['model_name']}`",
                    f"`{run['model_family']}`",
                    f"`{run['preprocess']}`",
                    pca_k,
                    _fmt_float(m["accuracy"]),
                    _fmt_float(m["macro_f1"]),
                    _fmt_float(m["excl_neutral_macro_f1"]),
                    _fmt_float(m["disgust_recall"]),
                    _fmt_float(m["fear_recall"]),
                ]
            )
        pca_section = [
            "## 3. Six-Family Classical ML & Dimensionality-Reduction Benchmark (5-Fold CV OOF)",
            _md_table(
                [
                    "Model",
                    "Family",
                    "Preprocess",
                    "PCA/SVD k",
                    "7-Class Acc",
                    "7-Class Macro-F1",
                    "Excl-Neutral Macro-F1",
                    "Disgust Recall",
                    "Fear Recall",
                ],
                fam_rows,
                [":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
        ]
        if "ablation_curves" in figures:
            pca_section.append(
                f"\n![Preprocessing Mode and Dimensionality Reduction Ablations]({figures['ablation_curves']['relative_link']})"
            )
        sections.append("\n\n".join(pca_section))

    # Section 4: Preprocessing-Mode Ablation
    if mode_data is not None:
        mode_rows = []
        for run in sorted(
            mode_data["runs"],
            key=lambda r: (
                MODE_ORDER.index(r["mode"]) if r["mode"] in MODE_ORDER else 99,
                -r["cv_oof"]["macro_f1"],
            ),
        ):
            m = run["cv_oof"]
            mode_rows.append(
                [
                    f"`{run['mode']}`",
                    f"`{run['model_name']}`",
                    f"`{run['model_family']}`",
                    _fmt_float(m["accuracy"]),
                    _fmt_float(m["macro_f1"]),
                    _fmt_float(m["excl_neutral_macro_f1"]),
                    _fmt_float(m["disgust_recall"]),
                    _fmt_float(m["fear_recall"]),
                ]
            )
        mode_section = [
            "## 4. Preprocessing-Mode Ablation (`harmonized`, `raw`, `tightface`, `degraded`)",
            _md_table(
                [
                    "Mode",
                    "Model",
                    "Family",
                    "7-Class Acc",
                    "7-Class Macro-F1",
                    "Excl-Neutral Macro-F1",
                    "Disgust Recall",
                    "Fear Recall",
                ],
                mode_rows,
                [":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:"],
            ),
        ]
        if pca_data is None and "ablation_curves" in figures:
            mode_section.append(
                f"\n![Preprocessing Mode Ablation]({figures['ablation_curves']['relative_link']})"
            )
        sections.append("\n\n".join(mode_section))

    # Section 5: Class-Imbalance Mitigation Study
    if imb_data is not None:
        imb_rows = []
        ordered_cats = [c for c in IMBALANCE_CATEGORY_ORDER if c in imb_data["category_best"]]
        for c in imb_data["category_best"]:
            if c not in ordered_cats:
                ordered_cats.append(c)
        for cat in ordered_cats:
            run = imb_data["category_best"][cat]
            before = run["before"]
            after = run["after"]
            imb_rows.append(
                [
                    IMBALANCE_CATEGORY_LABELS.get(cat, cat),
                    f"`{run['run_id']}`",
                    _fmt_float(before["macro_f1"]),
                    f"**{_fmt_float(after['macro_f1'])}**",
                    _fmt_float(after["excl_neutral_macro_f1"]),
                    _fmt_float(after["disgust_recall"]),
                    _fmt_float(after["fear_recall"]),
                    _fmt_float(run.get("before_log_loss")),
                    _fmt_float(run.get("after_log_loss")),
                ]
            )
        imb_section = [
            "## 5. Class-Imbalance Mitigation Study (In-Fold Strategies & OOF Post-Processing)",
            _md_table(
                [
                    "Category",
                    "Best Configuration (`run_id`)",
                    "Before Macro-F1",
                    "After Macro-F1",
                    "Excl-Neutral Macro-F1",
                    "Disgust Recall",
                    "Fear Recall",
                    "Before Log-Loss",
                    "After Log-Loss",
                ],
                imb_rows,
                [":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
        ]
        if "imbalance_comparison" in figures:
            imb_section.append(
                f"\n![Class-Imbalance Strategy Comparison]({figures['imbalance_comparison']['relative_link']})"
            )
        sections.append("\n\n".join(imb_section))

    # Section 6: Ensembles & Split Consistency (CV OOF vs head_val vs test_clean)
    if train_data is not None:
        split_rows: list[list[str]] = []
        cv_cmp = train_data["cv_comparison"]
        hv_cmp = train_data.get("head_val_comparison") or {}
        tc_eval = train_data.get("test_clean_evaluation") or {}
        winning_ensemble = str(train_data["selection"].get("winning_ensemble", "oof_stacking_ensemble"))

        for cand_key, cand in cv_cmp.items():
            for stage_label, m, ll in (
                ("Raw", cand["before"], cand.get("before_log_loss")),
                (f"Post ({cand['postprocess']})", cand["after"], cand.get("after_log_loss")),
            ):
                split_rows.append(
                    [
                        f"`{cand_key}`",
                        "5-Fold CV OOF",
                        stage_label,
                        _fmt_float(m["accuracy"]),
                        _fmt_float(m["macro_f1"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                        _fmt_float(ll),
                    ]
                )
        for cand_key, cand in hv_cmp.items():
            for stage_label, m, ll in (
                ("Raw", cand["raw_metrics"], cand.get("raw_log_loss")),
                ("Post", cand["metrics"], cand.get("log_loss")),
            ):
                split_rows.append(
                    [
                        f"`{cand_key}`",
                        f"`head_val`{head_val_n_paren}",
                        stage_label,
                        _fmt_float(m["accuracy"]),
                        _fmt_float(m["macro_f1"]),
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                        _fmt_float(ll),
                    ]
                )
        for role, label_name in (("standalone", "standalone"), ("ensemble", winning_ensemble)):
            if role not in tc_eval:
                continue
            entry = tc_eval[role]
            for stage_label, m_key, extra_key in (
                ("Raw", "raw", "raw_extra"),
                ("Post-Processed", "postprocessed", "postprocessed_extra"),
            ):
                m = entry[m_key]
                ll = (entry.get(extra_key) or {}).get("log_loss")
                split_rows.append(
                    [
                        f"**`{label_name}`**",
                        f"**`test_clean`{test_n_paren}**",
                        stage_label,
                        _fmt_float(m["accuracy"]),
                        f"**{_fmt_float(m['macro_f1'])}**",
                        _fmt_float(m["excl_neutral_macro_f1"]),
                        _fmt_float(m["disgust_recall"]),
                        _fmt_float(m["fear_recall"]),
                        _fmt_float(ll),
                    ]
                )

        ens_section = [
            "## 6. Ensembles & Split Consistency (5-Fold CV OOF vs `head_val` vs Held-Out `test_clean`)",
            _md_table(
                [
                    "Candidate",
                    "Split",
                    "Stage",
                    "7-Class Acc",
                    "7-Class Macro-F1",
                    "Excl-Neutral Macro-F1",
                    "Disgust Recall",
                    "Fear Recall",
                    "Log-Loss",
                ],
                split_rows,
                [":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
        ]
        if "confusion_matrix_standalone" in figures:
            ens_section.append(
                f"\n![Standalone Confusion Matrix]({figures['confusion_matrix_standalone']['relative_link']})"
            )
        if "confusion_matrix_ensemble" in figures:
            ens_section.append(
                f"\n![Ensemble Confusion Matrix]({figures['confusion_matrix_ensemble']['relative_link']})"
            )
        sections.append("\n\n".join(ens_section))
    elif "confusion_matrix_standalone" in figures:
        sections.append(
            "## 6. Top Model Confusion Matrix\n\n"
            f"![Top Benchmark Model Confusion Matrix]({figures['confusion_matrix_standalone']['relative_link']})"
        )

    # Section 7: Per-Class Recall Analysis
    if recall_rows:
        pc_rows = []
        for model_label, rec_map in recall_rows.items():
            pc_rows.append(
                [model_label] + [_fmt_float(rec_map[cls_name]) for cls_name in CLASS_NAMES]
            )
        pc_section = [
            "## 7. Per-Class Recall Breakdown (Canonical 7-Class Ordering)",
            _md_table(
                ["Model / Strategy"] + [c.capitalize() for c in CLASS_NAMES],
                pc_rows,
                [":---"] + ["---:"] * len(CLASS_NAMES),
            ),
        ]
        if "per_class_recall_heatmap" in figures:
            pc_section.append(
                f"\n![Per-Class Recall Heatmap]({figures['per_class_recall_heatmap']['relative_link']})"
            )
        sections.append("\n\n".join(pc_section))

    # Section 8: Probability Calibration & Reliability
    if cal_series:
        cal_rows = [
            [
                label,
                str(cal["n_bins"]),
                _fmt_float(cal["ece"]),
                _fmt_float(cal["mce"]),
            ]
            for label, cal in cal_series.items()
        ]
        cal_section = [
            f"## 8. Probability Calibration & Reliability ({cal_split_label})",
            _md_table(
                ["Model / Stage", "Bins", "ECE", "MCE"],
                cal_rows,
                [":---", "---:", "---:", "---:"],
            ),
        ]
        if "calibration_reliability" in figures:
            cal_section.append(
                f"\n![Calibration Reliability Diagram]({figures['calibration_reliability']['relative_link']})"
            )
        sections.append("\n\n".join(cal_section))

    report_text = "\n\n---\n\n".join(sections) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    headline: dict[str, Any] = {}
    if pca_data is not None:
        top_bench = pca_data["leaderboard"][0]
        headline["best_benchmark_model"] = {
            "run_id": top_bench["run_id"],
            "model_name": top_bench["model_name"],
            "model_family": top_bench["model_family"],
            "macro_f1": top_bench["cv_oof"]["macro_f1"],
        }
    if imb_data is not None:
        headline["best_imbalance_strategy"] = imb_data["best_by_macro_f1"]
    if train_data is not None:
        headline["selection"] = train_data["selection"]
        if train_data.get("test_clean_evaluation") is not None:
            tc = train_data["test_clean_evaluation"]
            headline["test_clean_postprocessed"] = {
                role: {
                    "accuracy": entry["postprocessed"]["accuracy"],
                    "macro_f1": entry["postprocessed"]["macro_f1"],
                    "excl_neutral_macro_f1": entry["postprocessed"]["excl_neutral_macro_f1"],
                    "disgust_recall": entry["postprocessed"]["disgust_recall"],
                    "fear_recall": entry["postprocessed"]["fear_recall"],
                }
                for role, entry in tc.items()
            }

    result: dict[str, Any] = {
        "report_path": str(report_path),
        "figures_dir": str(fig_dir),
        "inputs_present": {
            "mode_ablation": mode_data is not None,
            "pca_ablation": pca_data is not None,
            "imbalance_study": imb_data is not None,
            "train_summary": train_data is not None,
        },
        "figures": figures,
        "headline_metrics": headline,
    }

    if summary_json is not None:
        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
