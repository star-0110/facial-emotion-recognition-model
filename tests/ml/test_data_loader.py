import json

import numpy as np
import pytest

from src.ml.data import load_rafdb


def _write_npy(path, value):
    np.save(path, value)


def test_loader_applies_dedup_clean_and_head_indices(tmp_path):
    mode_dir = tmp_path / "outputs" / "embeddings" / "harmonized"
    mode_dir.mkdir(parents=True)

    train_embeddings = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    train_labels = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    test_embeddings = np.arange(100, 116, dtype=np.float32).reshape(4, 4)
    test_labels = np.array([0, 1, 0, 1], dtype=np.int64)
    _write_npy(mode_dir / "train_embeddings.npy", train_embeddings)
    _write_npy(mode_dir / "train_labels.npy", train_labels)
    _write_npy(mode_dir / "test_embeddings.npy", test_embeddings)
    _write_npy(mode_dir / "test_labels.npy", test_labels)

    (tmp_path / "outputs" / "train_dedup_indices.json").write_text(
        json.dumps([0, 1, 2, 3, 4, 6])
    )
    (tmp_path / "outputs" / "test_clean_indices.json").write_text(
        json.dumps([0, 2, 3])
    )
    (tmp_path / "outputs" / "head" / "split_indices.json").parent.mkdir(
        parents=True
    )
    (tmp_path / "outputs" / "head" / "split_indices.json").write_text(
        json.dumps({"train_indices": [0, 1, 2, 3, 4], "val_indices": [6]})
    )

    data = load_rafdb(mode="harmonized", project_root=tmp_path)

    np.testing.assert_array_equal(data.train_labels, [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(data.test_labels, [0, 0, 1])
    assert data.train_indices == [0, 1, 2, 3, 4, 6]
    assert data.test_indices == [0, 2, 3]
    assert data.head_val_indices == [6]
    assert data.head_train_indices == [0, 1, 2, 3, 4]


def test_loader_rejects_missing_optional_auxiliary_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="FER-2013"):
        load_rafdb(
            mode="harmonized",
            project_root=tmp_path,
            include_fer2013=True,
        )
