from pathlib import Path

import numpy as np

from src.ml.data import load_rafdb


def test_committed_harmonized_loader_smoke():
    project_root = Path.cwd()
    data = load_rafdb(mode="harmonized", project_root=project_root)

    assert data.train_embeddings.shape == (16374, 1024)
    assert data.train_labels.shape == (16374,)
    assert data.test_embeddings.shape == (3625, 1024)
    assert data.test_labels.shape == (3625,)
    assert len(data.head_train_indices) == 13917
    assert len(data.head_val_indices) == 2457
    assert set(data.head_train_indices).isdisjoint(data.head_val_indices)
