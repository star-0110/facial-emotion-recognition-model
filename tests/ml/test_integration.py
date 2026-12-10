import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import VALID_MODES, load_rafdb


class TestIntegration(unittest.TestCase):
    def test_committed_all_four_rafdb_modes_loader_smoke(self) -> None:
        for mode in VALID_MODES:
            data = load_rafdb(mode=mode, project_root=PROJECT_ROOT)
            self.assertEqual(data.train_embeddings.shape, (16374, 1024))
            self.assertEqual(data.train_labels.shape, (16374,))
            self.assertEqual(data.test_embeddings.shape, (3625, 1024))
            self.assertEqual(data.test_labels.shape, (3625,))
            self.assertEqual(len(data.head_train_indices), 13917)
            self.assertEqual(len(data.head_val_indices), 2457)
            self.assertTrue(set(data.head_train_indices).isdisjoint(data.head_val_indices))

    def test_cli_runs_directly_and_writes_metrics_and_oof_probs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            n_train_full = 42
            n_test_full = 14
            dim = 8

            train_x = rng.normal(size=(n_train_full, dim)).astype(np.float32)
            train_y = np.tile(np.arange(7, dtype=np.int64), 6)
            test_x = rng.normal(loc=10.0, size=(n_test_full, dim)).astype(np.float32)
            test_y = np.tile(np.arange(7, dtype=np.int64), 2)

            emb_dir = root / "outputs" / "embeddings" / "harmonized"
            emb_dir.mkdir(parents=True)
            np.save(emb_dir / "train_embeddings.npy", train_x)
            np.save(emb_dir / "train_labels.npy", train_y)
            np.save(emb_dir / "test_embeddings.npy", test_x)
            np.save(emb_dir / "test_labels.npy", test_y)

            # 35 dedup rows (5 per class for 5-fold CV)
            dedup_indices = list(range(35))
            test_clean_indices = list(range(10))
            head_train = list(range(28))
            head_val = list(range(28, 35))

            (root / "outputs" / "train_dedup_indices.json").write_text(
                json.dumps(dedup_indices), encoding="utf-8"
            )
            (root / "outputs" / "test_clean_indices.json").write_text(
                json.dumps(test_clean_indices), encoding="utf-8"
            )
            head_dir = root / "outputs" / "head"
            head_dir.mkdir(parents=True)
            (head_dir / "split_indices.json").write_text(
                json.dumps({"train_indices": head_train, "val_indices": head_val}),
                encoding="utf-8",
            )

            out_json = root / "outputs" / "ml" / "baseline_metrics.json"
            out_npz_arg = root / "outputs" / "ml" / "baseline_oof"
            out_npz = root / "outputs" / "ml" / "baseline_oof.npz"

            # Execute directly without PYTHONPATH to verify standalone script invocation
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_baseline.py"),
                    "--project-root",
                    str(root),
                    "--mode",
                    "harmonized",
                    "--preprocess",
                    "l2_pca",
                    "--pca-components",
                    "4",
                    "--output",
                    str(out_json),
                    "--oof-output",
                    str(out_npz_arg),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_npz.is_file())

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["metadata"]["oof_probabilities_path"],
                "outputs/ml/baseline_oof.npz",
            )
            self.assertFalse(payload["metadata"]["test_clean_used"])
            self.assertEqual(payload["metadata"]["train_rows_dedup"], 35)
            self.assertEqual(payload["metadata"]["test_rows_clean"], 10)
            self.assertEqual(set(payload["models"]), {"logistic_regression", "shrinkage_lda"})

            with np.load(out_npz) as archive:
                for model_name in ("logistic_regression", "shrinkage_lda"):
                    probs = archive[f"{model_name}__cv_oof_probs"]
                    self.assertEqual(probs.shape, (35, 7))
                    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
                    head_probs = archive[f"{model_name}__head_val_probs"]
                    self.assertEqual(head_probs.shape, (7, 7))
                    np.testing.assert_allclose(head_probs.sum(axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
