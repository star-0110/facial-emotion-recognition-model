from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


VALID_MODES = ("harmonized", "raw", "tightface", "degraded", "aligned")
CLASS_NAMES = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")


@dataclass
class RAFData:
    full_train_embeddings: np.ndarray
    full_train_labels: np.ndarray
    train_embeddings: np.ndarray
    train_labels: np.ndarray
    test_embeddings: np.ndarray
    test_labels: np.ndarray
    train_indices: list[int]
    test_indices: list[int]
    head_train_indices: list[int]
    head_val_indices: list[int]
    class_names: tuple[str, ...] = CLASS_NAMES
    auxiliary_datasets: tuple[tuple[np.ndarray, np.ndarray], ...] = ()


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"Required split file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_index_list(
    value: object,
    *,
    length: int,
    name: str,
    require_sorted: bool = True,
) -> list[int]:
    if not isinstance(value, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        raise ValueError(f"{name} must be a JSON array of integers")
    indices = list(value)
    unique_indices = set(indices)
    if len(unique_indices) != len(indices):
        raise ValueError(f"{name} must contain unique indices")
    if require_sorted and indices != sorted(unique_indices):
        raise ValueError(f"{name} must contain sorted unique indices")
    if indices and (min(indices) < 0 or max(indices) >= length):
        raise ValueError(f"{name} contains an index outside [0, {length - 1}]")
    return indices


def _load_npy(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required embedding file not found: {path}")
    return np.load(path)


def _exact_row_overlap(left: np.ndarray, right: np.ndarray) -> bool:
    left_hashes = {row.tobytes() for row in np.asarray(left)}
    return any(row.tobytes() in left_hashes for row in np.asarray(right))


def _check_optional_auxiliary(
    project_root: Path,
    include_fer2013: bool,
    include_affectnet: bool,
    mode: str = "harmonized",
) -> list[tuple[str, Path, str]]:
    requests: list[tuple[str, Path, str]] = []
    if include_fer2013:
        requests.append(
            ("FER-2013", project_root / "outputs" / "embeddings" / "fer2013", "fer")
        )
    if include_affectnet:
        aff_aligned = project_root / "outputs" / "embeddings" / f"affectnet_{mode}"
        aff_dir = aff_aligned if (mode != "harmonized" and aff_aligned.is_dir()) else (project_root / "outputs" / "embeddings" / "affectnet")
        requests.append(("AffectNet", aff_dir, "affectnet"))
    for name, directory, dup_name in requests:
        train_embeddings = directory / "train_embeddings.npy"
        train_labels = directory / "train_labels.npy"
        dup_indices = project_root / "outputs" / f"{dup_name}_dup_indices.json"
        missing = [
            str(p)
            for p in (train_embeddings, train_labels, dup_indices)
            if not p.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{name} auxiliary data was requested but is missing. "
                f"Provide train_embeddings.npy, train_labels.npy, and "
                f"{dup_indices.name}; missing: {', '.join(missing)}"
            )
    return requests


def load_auxiliary_training_data(
    project_root: Path | str,
    include_fer2013: bool = False,
    include_affectnet: bool = False,
    mode: str = "harmonized",
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    root = Path(project_root)
    requests = _check_optional_auxiliary(root, include_fer2013, include_affectnet, mode=mode)
    loaded: list[tuple[np.ndarray, np.ndarray]] = []
    for name, directory, dup_name in requests:
        embeddings = _load_npy(directory / "train_embeddings.npy")
        labels = _load_npy(directory / "train_labels.npy")
        if embeddings.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"{name} auxiliary embeddings/labels have invalid shapes")
        if embeddings.shape[0] != labels.shape[0]:
            raise ValueError(f"{name} auxiliary embeddings and labels have different row counts")
        if not np.isfinite(embeddings).all():
            raise ValueError(f"{name} auxiliary embeddings contain NaN or infinite values")
        dup_indices = _validate_index_list(
            _read_json(root / "outputs" / f"{dup_name}_dup_indices.json"),
            length=embeddings.shape[0],
            name=f"{name} duplicate indices",
            require_sorted=False,
        )
        keep_mask = np.ones(embeddings.shape[0], dtype=bool)
        if dup_indices:
            keep_mask[np.asarray(dup_indices, dtype=np.int64)] = False
        kept_labels = np.asarray(labels[keep_mask], dtype=np.int64)
        if set(np.unique(kept_labels).tolist()) - set(range(len(CLASS_NAMES))):
            raise ValueError(f"{name} auxiliary labels must be integer class IDs in [0, 6]")
        loaded.append(
            (
                np.asarray(embeddings[keep_mask], dtype=np.float32),
                kept_labels,
            )
        )
    return tuple(loaded)


def load_rafdb(
    mode: str = "harmonized",
    project_root: Path | str = ".",
    include_fer2013: bool = False,
    include_affectnet: bool = False,
) -> RAFData:
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown RAF-DB mode {mode!r}; choose from {VALID_MODES}")

    root = Path(project_root)
    _check_optional_auxiliary(root, include_fer2013, include_affectnet, mode=mode)

    embedding_dir = root / "outputs" / "embeddings" / mode
    train_full = _load_npy(embedding_dir / "train_embeddings.npy")
    train_labels_full = _load_npy(embedding_dir / "train_labels.npy")
    test_full = _load_npy(embedding_dir / "test_embeddings.npy")
    test_labels_full = _load_npy(embedding_dir / "test_labels.npy")

    for name, embeddings, labels in (
        ("train", train_full, train_labels_full),
        ("test", test_full, test_labels_full),
    ):
        if embeddings.ndim != 2:
            raise ValueError(f"{name} embeddings must be a 2D array")
        if labels.ndim != 1:
            raise ValueError(f"{name} labels must be a 1D array")
    if train_full.shape[0] != train_labels_full.shape[0]:
        raise ValueError("RAF-DB train embeddings and labels have different row counts")
    if test_full.shape[0] != test_labels_full.shape[0]:
        raise ValueError("RAF-DB test embeddings and labels have different row counts")
    if train_full.shape[1] != test_full.shape[1]:
        raise ValueError("RAF-DB train and test embedding dimensions differ")
    if not np.isfinite(train_full).all() or not np.isfinite(test_full).all():
        raise ValueError("RAF-DB embeddings contain NaN or infinite values")

    train_indices = _validate_index_list(
        _read_json(root / "outputs" / "train_dedup_indices.json"),
        length=train_full.shape[0],
        name="train_dedup_indices",
    )
    test_indices = _validate_index_list(
        _read_json(root / "outputs" / "test_clean_indices.json"),
        length=test_full.shape[0],
        name="test_clean_indices",
    )
    head_split = _read_json(root / "outputs" / "head" / "split_indices.json")
    if not isinstance(head_split, dict):
        raise ValueError("Head split indices must be a JSON object")
    head_train = head_split.get("train_indices")
    head_val = head_split.get("val_indices")
    if not isinstance(head_train, list) or not isinstance(head_val, list):
        raise ValueError("Head split must contain train_indices and val_indices lists")

    head_train_indices = _validate_index_list(
        head_train,
        length=train_full.shape[0],
        name="head train_indices",
        require_sorted=False,
    )
    head_val_indices = _validate_index_list(
        head_val,
        length=train_full.shape[0],
        name="head val_indices",
        require_sorted=False,
    )
    head_train_set = set(head_train_indices)
    head_val_set = set(head_val_indices)
    if head_train_set & head_val_set:
        raise ValueError("Head train and validation splits overlap")
    train_index_set = set(train_indices)
    if not head_train_set.issubset(train_index_set):
        raise ValueError("Head train indices are not within deduplicated train indices")
    if not head_val_set.issubset(train_index_set):
        raise ValueError("Head validation indices are not within deduplicated train indices")
    if (head_train_set | head_val_set) != train_index_set:
        raise ValueError("Head train and validation splits do not partition deduplicated train indices")

    train_embeddings = np.asarray(train_full[np.asarray(train_indices)], dtype=np.float32)
    train_labels = np.asarray(train_labels_full[np.asarray(train_indices)], dtype=np.int64)
    test_embeddings = np.asarray(test_full[np.asarray(test_indices)], dtype=np.float32)
    test_labels = np.asarray(test_labels_full[np.asarray(test_indices)], dtype=np.int64)

    valid_label_ids = set(range(len(CLASS_NAMES)))
    if set(np.unique(train_labels).tolist()) - valid_label_ids:
        raise ValueError("RAF-DB train labels must be integer class IDs in [0, 6]")
    if set(np.unique(test_labels).tolist()) - valid_label_ids:
        raise ValueError("RAF-DB test labels must be integer class IDs in [0, 6]")
    if _exact_row_overlap(train_embeddings, test_embeddings):
        raise ValueError(
            "Exact embedding overlap detected between deduplicated train and clean test"
        )

    auxiliary_datasets = load_auxiliary_training_data(
        root, include_fer2013, include_affectnet, mode=mode
    )
    for aux_x, _ in auxiliary_datasets:
        if aux_x.shape[1] != train_embeddings.shape[1]:
            raise ValueError("Auxiliary embedding dimension does not match RAF-DB embeddings")

    return RAFData(
        full_train_embeddings=np.asarray(train_full, dtype=np.float32),
        full_train_labels=np.asarray(train_labels_full, dtype=np.int64),
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        test_embeddings=test_embeddings,
        test_labels=test_labels,
        train_indices=train_indices,
        test_indices=test_indices,
        head_train_indices=head_train_indices,
        head_val_indices=head_val_indices,
        auxiliary_datasets=auxiliary_datasets,
    )
