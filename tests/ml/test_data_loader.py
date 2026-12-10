import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import VALID_MODES, load_rafdb


def _create_synthetic_project(
    root: Path,
    *,
    modes: tuple[str, ...] = ("harmonized",),
    train_embeddings: np.ndarray | None = None,
    test_embeddings: np.ndarray | None = None,
    head_train_indices: list[int] | None = None,
    head_val_indices: list[int] | None = None,
) -> None:
    train_x = (
        train_embeddings
        if train_embeddings is not None
        else np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    )
    train_y = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    test_x = (
        test_embeddings
        if test_embeddings is not None
        else np.arange(100, 116, dtype=np.float32).reshape(4, 4)
    )
    test_y = np.array([0, 1, 0, 1], dtype=np.int64)

    for mode in modes:
        mode_dir = root / "outputs" / "embeddings" / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        np.save(mode_dir / "train_embeddings.npy", train_x)
        np.save(mode_dir / "train_labels.npy", train_y)
        np.save(mode_dir / "test_embeddings.npy", test_x)
        np.save(mode_dir / "test_labels.npy", test_y)

    (root / "outputs" / "train_dedup_indices.json").write_text(
        json.dumps([0, 1, 2, 3, 4, 6]),
        encoding="utf-8",
    )
    (root / "outputs" / "test_clean_indices.json").write_text(
        json.dumps([0, 2, 3]),
        encoding="utf-8",
    )
    head_path = root / "outputs" / "head" / "split_indices.json"
    head_path.parent.mkdir(parents=True, exist_ok=True)
    head_path.write_text(
        json.dumps(
            {
                "train_indices": head_train_indices if head_train_indices is not None else [0, 1, 2, 3, 4],
                "val_indices": head_val_indices if head_val_indices is not None else [6],
            }
        ),
        encoding="utf-8",
    )


class TestDataLoader(unittest.TestCase):
    def test_loader_applies_dedup_clean_and_head_indices_across_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_project(root, modes=VALID_MODES)

            for mode in VALID_MODES:
                data = load_rafdb(mode=mode, project_root=root)
                np.testing.assert_array_equal(data.train_labels, [0, 0, 1, 1, 0, 0])
                np.testing.assert_array_equal(data.test_labels, [0, 0, 1])
                self.assertEqual(data.train_indices, [0, 1, 2, 3, 4, 6])
                self.assertEqual(data.test_indices, [0, 2, 3])
                self.assertEqual(data.head_train_indices, [0, 1, 2, 3, 4])
                self.assertEqual(data.head_val_indices, [6])

    def test_loader_rejects_unknown_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Unknown RAF-DB mode"):
                load_rafdb(mode="invalid_mode", project_root=tmp)

    def test_loader_rejects_exact_train_test_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_x = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
            test_x = np.arange(100, 116, dtype=np.float32).reshape(4, 4)
            test_x[2] = train_x[0]  # both indices are in clean/dedup sets
            _create_synthetic_project(root, train_embeddings=train_x, test_embeddings=test_x)

            with self.assertRaisesRegex(ValueError, "overlap"):
                load_rafdb(mode="harmonized", project_root=root)

    def test_loader_rejects_duplicate_and_overlapping_head_split_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_project(
                root,
                head_train_indices=[0, 0, 1, 2, 3, 4],
                head_val_indices=[6],
            )
            with self.assertRaisesRegex(ValueError, "unique"):
                load_rafdb(mode="harmonized", project_root=root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_project(
                root,
                head_train_indices=[0, 1, 2, 3, 4, 6],
                head_val_indices=[6],
            )
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_rafdb(mode="harmonized", project_root=root)

    def test_loader_rejects_missing_optional_auxiliary_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "FER-2013"):
                load_rafdb(
                    mode="harmonized",
                    project_root=tmp,
                    include_fer2013=True,
                )

    def test_loader_ingests_fer2013_and_affectnet_excluding_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_project(root)

            fer_dir = root / "outputs" / "embeddings" / "fer2013"
            fer_dir.mkdir(parents=True)
            fer_x = np.arange(200, 220, dtype=np.float32).reshape(5, 4)
            fer_y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
            np.save(fer_dir / "train_embeddings.npy", fer_x)
            np.save(fer_dir / "train_labels.npy", fer_y)
            (root / "outputs" / "fer_dup_indices.json").write_text(
                json.dumps([1, 3]),
                encoding="utf-8",
            )

            aff_dir = root / "outputs" / "embeddings" / "affectnet"
            aff_dir.mkdir(parents=True)
            aff_x = np.arange(300, 316, dtype=np.float32).reshape(4, 4)
            aff_y = np.array([2, 5, 6, 1], dtype=np.int64)
            np.save(aff_dir / "train_embeddings.npy", aff_x)
            np.save(aff_dir / "train_labels.npy", aff_y)
            (root / "outputs" / "affectnet_dup_indices.json").write_text(
                json.dumps([0]),
                encoding="utf-8",
            )

            data = load_rafdb(
                mode="harmonized",
                project_root=root,
                include_fer2013=True,
                include_affectnet=True,
            )

            self.assertEqual(len(data.auxiliary_datasets), 2)
            loaded_fer_x, loaded_fer_y = data.auxiliary_datasets[0]
            loaded_aff_x, loaded_aff_y = data.auxiliary_datasets[1]
            np.testing.assert_array_equal(loaded_fer_x, fer_x[[0, 2, 4]])
            np.testing.assert_array_equal(loaded_fer_y, [0, 2, 4])
            np.testing.assert_array_equal(loaded_aff_x, aff_x[[1, 2, 3]])
            np.testing.assert_array_equal(loaded_aff_y, [5, 6, 1])


if __name__ == "__main__":
    unittest.main()
