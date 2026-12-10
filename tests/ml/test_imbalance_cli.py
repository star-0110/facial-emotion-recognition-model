import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestImbalanceStudyCLI(unittest.TestCase):
    def _create_synthetic_project(self, root: Path) -> tuple[int, int]:
        rng = np.random.default_rng(101)
        # Imbalanced synthetic RAF-DB-like layout with >= 6 per class so 3-fold CV works
        counts = [18, 6, 6, 30, 24, 15, 12]
        dim = 8
        centers = rng.normal(size=(7, dim))
        xs, ys = [], []
        for cls, n in enumerate(counts):
            pts = centers[cls] + 0.8 * rng.normal(size=(n, dim))
            pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
            xs.append(pts.astype(np.float32))
            ys.append(np.full(n, cls, dtype=np.int64))
        train_x = np.vstack(xs)
        train_y = np.concatenate(ys)
        n_train = train_x.shape[0]

        # Distinct clean test split (never touched by CV or post-processing)
        test_x = rng.normal(loc=25.0, size=(14, dim)).astype(np.float32)
        test_y = np.tile(np.arange(7, dtype=np.int64), 2)

        emb_dir = root / "outputs" / "embeddings" / "harmonized"
        emb_dir.mkdir(parents=True)
        np.save(emb_dir / "train_embeddings.npy", train_x)
        np.save(emb_dir / "train_labels.npy", train_y)
        np.save(emb_dir / "test_embeddings.npy", test_x)
        np.save(emb_dir / "test_labels.npy", test_y)

        dedup_indices = list(range(n_train))
        test_clean_indices = list(range(10))
        head_train = list(range(n_train - 14))
        head_val = list(range(n_train - 14, n_train))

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
        return n_train, len(test_clean_indices)

    def test_cli_compares_all_four_mitigation_categories_without_touching_test_clean(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_train, n_test_clean = self._create_synthetic_project(root)
            out_json = root / "outputs" / "ml" / "imbalance_study.json"
            out_npz_arg = root / "outputs" / "ml" / "imbalance_oof"
            out_npz = root / "outputs" / "ml" / "imbalance_oof.npz"

            # Execute directly without PYTHONPATH to verify standalone invocation
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_imbalance_study.py"),
                    "--project-root",
                    str(root),
                    "--mode",
                    "harmonized",
                    "--model",
                    "logistic_regression",
                    "--preprocess",
                    "l2_pca",
                    "--pca-components",
                    "5",
                    "--n-splits",
                    "3",
                    "--seed",
                    "42",
                    "--weightings",
                    "unweighted",
                    "effective_number",
                    "--oversamplers",
                    "smote",
                    "embedding_mixup",
                    "--undersamplers",
                    "tomek_links",
                    "--postprocess",
                    "none",
                    "temperature",
                    "prior_adjustment",
                    "logit_bias",
                    "temperature+logit_bias",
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
            meta = payload["metadata"]
            self.assertFalse(meta["test_clean_used"])
            self.assertEqual(meta["train_rows_dedup"], n_train)
            self.assertEqual(meta["test_rows_clean"], n_test_clean)
            self.assertEqual(meta["oof_probabilities_path"], "outputs/ml/imbalance_oof.npz")

            # 5 CV arms (unweighted, effective_number, smote, embedding_mixup, tomek_links)
            # x 5 postprocess methods = 25 comparison runs
            runs = payload["runs"]
            self.assertEqual(len(runs), 25)
            arm_categories = {run["arm_category"] for run in runs}
            self.assertEqual(
                arm_categories,
                {"baseline", "weighting", "oversampling", "undersampling_hybrid"},
            )
            postprocesses = {run["postprocess"] for run in runs}
            self.assertEqual(
                postprocesses,
                {"none", "temperature", "prior_adjustment", "logit_bias", "temperature+logit_bias"},
            )

            for run in runs:
                self.assertEqual(run["evaluation_mode"], "cross_fitted_oof")
                for section in ("before", "after"):
                    self.assertIn("macro_f1", run[section])
                    self.assertIn("excl_neutral_macro_f1", run[section])
                    self.assertIn("disgust_recall", run[section])
                    self.assertIn("fear_recall", run[section])
                self.assertAlmostEqual(
                    run["delta"]["macro_f1"],
                    run["after"]["macro_f1"] - run["before"]["macro_f1"],
                    places=12,
                )
                if run["postprocess"] == "none":
                    self.assertAlmostEqual(run["delta"]["macro_f1"], 0.0, places=12)
                if run["postprocess"] == "logit_bias":
                    self.assertEqual(
                        run["postprocess_params"]["adjustment"]["method"], "logit_bias"
                    )
                    self.assertEqual(
                        len(run["postprocess_params"]["adjustment"]["bias_vector"]), 7
                    )

            self.assertIn("best_by_macro_f1", payload)
            with np.load(out_npz) as archive:
                self.assertEqual(archive["train_labels"].shape, (n_train,))
                self.assertIn("unweighted__none__raw_oof_probs", archive)
                probs = archive["unweighted__none__raw_oof_probs"]
                self.assertEqual(probs.shape, (n_train, 7))
                np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_cli_grid_mode_and_invalid_postprocess_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_synthetic_project(root)
            out_json = root / "outputs" / "ml" / "grid_study.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_imbalance_study.py"),
                    "--project-root",
                    str(root),
                    "--n-splits",
                    "3",
                    "--weightings",
                    "effective_number",
                    "--undersamplers",
                    "tomek_links",
                    "--grid",
                    "--postprocess",
                    "isotonic",
                    "--output",
                    str(out_json),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Grid CLI failed:\n{proc.stderr}")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["runs"]), 1)
            self.assertEqual(payload["runs"][0]["arm_category"], "combined")
            self.assertEqual(payload["runs"][0]["weighting"], "effective_number")
            self.assertEqual(payload["runs"][0]["sampler"], "tomek_links")
            self.assertEqual(payload["runs"][0]["postprocess"], "isotonic")

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_imbalance_study.py"),
                    "--project-root",
                    str(root),
                    "--postprocess",
                    "not_a_real_method",
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("Unknown postprocess", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
