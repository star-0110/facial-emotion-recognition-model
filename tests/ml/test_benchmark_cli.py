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

from src.ml.data import VALID_MODES
from src.ml.models import list_models


def _create_synthetic_benchmark_project(
    root: Path,
    *,
    modes: tuple[str, ...] = VALID_MODES,
    test_offset: float = 20.0,
) -> None:
    n_train_full = 42
    n_test_full = 14
    dim = 10

    train_y = np.tile(np.arange(7, dtype=np.int64), 6)
    test_y = np.tile(np.arange(7, dtype=np.int64), 2)

    for mode_idx, mode in enumerate(modes):
        rng = np.random.default_rng(100 + mode_idx)
        centers = rng.normal(scale=2.0, size=(7, dim)).astype(np.float32)
        train_x = centers[train_y] + rng.normal(scale=0.5, size=(n_train_full, dim)).astype(
            np.float32
        )
        test_x = (
            centers[test_y]
            + test_offset
            + rng.normal(scale=0.5, size=(n_test_full, dim)).astype(np.float32)
        )

        emb_dir = root / "outputs" / "embeddings" / mode
        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_dir / "train_embeddings.npy", train_x)
        np.save(emb_dir / "train_labels.npy", train_y)
        np.save(emb_dir / "test_embeddings.npy", test_x)
        np.save(emb_dir / "test_labels.npy", test_y)

    # 35 dedup rows (5 per class for 5-fold CV)
    (root / "outputs" / "train_dedup_indices.json").write_text(
        json.dumps(list(range(35))), encoding="utf-8"
    )
    (root / "outputs" / "test_clean_indices.json").write_text(
        json.dumps(list(range(10))), encoding="utf-8"
    )
    head_dir = root / "outputs" / "head"
    head_dir.mkdir(parents=True, exist_ok=True)
    (head_dir / "split_indices.json").write_text(
        json.dumps({"train_indices": list(range(28)), "val_indices": list(range(28, 35))}),
        encoding="utf-8",
    )


def _run_benchmark_cli(args: list[str], cwd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "ml_benchmark.py"),
            *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


class TestBenchmarkCLI(unittest.TestCase):
    def test_multi_mode_multi_preprocess_pca_svd_ablation_and_oof_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_benchmark_project(root, modes=VALID_MODES)

            out_json = root / "outputs" / "ml" / "ablation.json"
            out_oof_arg = root / "outputs" / "ml" / "ablation_oof"
            out_oof = root / "outputs" / "ml" / "ablation_oof.npz"

            # 2 modes x (raw + l2 + l2_pca@{4,6} + l2_svd@{4,6} = 6 feature combos) x 2 models = 24 runs
            proc = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--modes",
                    "harmonized",
                    "raw",
                    "--models",
                    "logistic_regression",
                    "xgboost",
                    "--preprocess",
                    "raw",
                    "l2",
                    "l2_pca",
                    "l2_svd",
                    "--pca-components",
                    "4",
                    "6",
                    "--params-json",
                    json.dumps({"xgboost": {"n_estimators": 10}}),
                    "--output",
                    str(out_json),
                    "--oof-output",
                    str(out_oof_arg),
                ],
                cwd=tmp,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_oof.is_file())

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            meta = payload["metadata"]
            self.assertFalse(meta["test_clean_used"])
            self.assertEqual(meta["modes"], ["harmonized", "raw"])
            self.assertEqual(meta["models"], ["logistic_regression", "xgboost"])
            self.assertEqual(meta["preprocess"], ["raw", "l2", "l2_pca", "l2_svd"])
            self.assertEqual(meta["pca_components"], [4, 6])
            self.assertEqual(meta["oof_probabilities_path"], "outputs/ml/ablation_oof.npz")
            self.assertEqual(meta["num_runs"], 24)
            self.assertEqual(len(payload["runs"]), 24)
            self.assertEqual(len(payload["leaderboard"]), 24)

            # Verify leaderboard is sorted descending by macro_f1
            macro_f1s = [entry["macro_f1"] for entry in payload["leaderboard"]]
            self.assertEqual(macro_f1s, sorted(macro_f1s, reverse=True))
            self.assertEqual(payload["leaderboard"][0]["rank"], 1)

            # Verify every run has required metrics and non-dim-reduction runs have pca_components=None
            seen_run_ids = set()
            for run in payload["runs"]:
                self.assertNotIn(run["run_id"], seen_run_ids)
                seen_run_ids.add(run["run_id"])
                self.assertFalse(run["test_clean_used"])
                if run["preprocess"] in ("raw", "l2"):
                    self.assertIsNone(run["pca_components"])
                else:
                    self.assertIn(run["pca_components"], (4, 6))
                cv = run["cv_oof"]
                for key in (
                    "accuracy",
                    "macro_f1",
                    "excl_neutral_accuracy",
                    "excl_neutral_macro_f1",
                    "per_class_recall",
                    "disgust_recall",
                    "fear_recall",
                    "confusion_matrix",
                ):
                    self.assertIn(key, cv)
                self.assertIsNotNone(run["head_validation"])

            with np.load(out_oof) as archive:
                for run in payload["runs"]:
                    probs = archive[f"{run['run_id']}__cv_oof_probs"]
                    self.assertEqual(probs.shape, (35, 7))
                    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_all_four_modes_all_nine_models_and_hyperparameter_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_benchmark_project(root, modes=VALID_MODES)

            # Run all 9 models on harmonized (fast overrides) without OOF archive
            out_all = root / "outputs" / "ml" / "all_models.json"
            fast_overrides = {
                "extra_trees": {"n_estimators": 10},
                "random_forest": {"n_estimators": 10},
                "lightgbm": {"n_estimators": 10},
                "xgboost": {"n_estimators": 10},
                "cosine_knn": {"n_neighbors": 5},
            }
            proc_all = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--modes",
                    "harmonized",
                    "--preprocess",
                    "l2",
                    "--params-json",
                    json.dumps(fast_overrides),
                    "--skip-head-val",
                    "--output",
                    str(out_all),
                ],
                cwd=tmp,
            )
            self.assertEqual(proc_all.returncode, 0, msg=f"All-models CLI failed:\n{proc_all.stderr}")
            all_payload = json.loads(out_all.read_text(encoding="utf-8"))
            self.assertEqual(all_payload["metadata"]["models"], list(list_models()))
            self.assertIsNone(all_payload["metadata"]["oof_probabilities_path"])
            self.assertEqual(len(all_payload["runs"]), 9)
            self.assertEqual(
                len({run["model_family"] for run in all_payload["runs"]}),
                6,
            )
            self.assertTrue(all(run["head_validation"] is None for run in all_payload["runs"]))

            # Run all 4 modes + hyperparameter sweep on a model subset
            out_sweep = root / "outputs" / "ml" / "sweep.json"
            proc_sweep = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--modes",
                    *VALID_MODES,
                    "--models",
                    "logistic_regression",
                    "shrinkage_lda",
                    "--preprocess",
                    "l2",
                    "--sweep",
                    "--skip-head-val",
                    "--output",
                    str(out_sweep),
                ],
                cwd=tmp,
            )
            self.assertEqual(proc_sweep.returncode, 0, msg=f"Sweep CLI failed:\n{proc_sweep.stderr}")
            sweep_payload = json.loads(out_sweep.read_text(encoding="utf-8"))
            self.assertTrue(sweep_payload["metadata"]["sweep"])
            self.assertEqual(sweep_payload["metadata"]["modes"], list(VALID_MODES))
            # len(VALID_MODES) x (3 LR configs + 3 LDA configs)
            self.assertEqual(len(sweep_payload["runs"]), len(VALID_MODES) * 6)
            lr_cs = {
                run["model_params"]["C"]
                for run in sweep_payload["runs"]
                if run["model_name"] == "logistic_regression"
            }
            self.assertGreaterEqual(len(lr_cs), 2)

    def test_benchmark_never_depends_on_test_clean_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            root1, root2 = Path(tmp1), Path(tmp2)
            _create_synthetic_benchmark_project(root1, modes=("harmonized",), test_offset=20.0)
            _create_synthetic_benchmark_project(root2, modes=("harmonized",), test_offset=500.0)

            out1 = root1 / "bench.json"
            out2 = root2 / "bench.json"
            for root, out_path, cwd in ((root1, out1, tmp1), (root2, out2, tmp2)):
                proc = _run_benchmark_cli(
                    [
                        "--project-root",
                        str(root),
                        "--modes",
                        "harmonized",
                        "--models",
                        "logistic_regression",
                        "rbf_svm",
                        "--preprocess",
                        "l2_pca",
                        "--pca-components",
                        "4",
                        "--output",
                        str(out_path),
                    ],
                    cwd=cwd,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            p1 = json.loads(out1.read_text(encoding="utf-8"))
            p2 = json.loads(out2.read_text(encoding="utf-8"))
            for r1, r2 in zip(p1["runs"], p2["runs"]):
                self.assertEqual(r1["cv_oof"], r2["cv_oof"])
                self.assertEqual(r1["head_validation"], r2["head_validation"])

    def test_cli_rejects_missing_pca_components_and_invalid_params_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_benchmark_project(root, modes=("harmonized",))

            proc_missing_pca = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--models",
                    "logistic_regression",
                    "--preprocess",
                    "l2_svd",
                ],
                cwd=tmp,
            )
            self.assertNotEqual(proc_missing_pca.returncode, 0)
            self.assertIn("--pca-components", proc_missing_pca.stderr)

            proc_bad_json = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--models",
                    "logistic_regression",
                    "--params-json",
                    "[1, 2, 3]",
                ],
                cwd=tmp,
            )
            self.assertNotEqual(proc_bad_json.returncode, 0)
            self.assertIn("--params-json", proc_bad_json.stderr)

            proc_typo_model = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--models",
                    "xgboost",
                    "--params-json",
                    json.dumps({"xgbost": {"n_estimators": 10}}),
                ],
                cwd=tmp,
            )
            self.assertNotEqual(proc_typo_model.returncode, 0)
            self.assertIn("xgbost", proc_typo_model.stderr)

            proc_mixed_typo = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--models",
                    "xgboost",
                    "lightgbm",
                    "--params-json",
                    json.dumps({"xgboost": {"n_estimators": 10}, "lightgmb": {"num_leaves": 15}}),
                ],
                cwd=tmp,
            )
            self.assertNotEqual(proc_mixed_typo.returncode, 0)
            self.assertIn("lightgmb", proc_mixed_typo.stderr)

            proc_mixed_scalar = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--models",
                    "xgboost",
                    "--params-json",
                    json.dumps({"xgboost": {"n_estimators": 10}, "C": 1.0}),
                ],
                cwd=tmp,
            )
            self.assertNotEqual(proc_mixed_scalar.returncode, 0)
            self.assertIn("C", proc_mixed_scalar.stderr)

    def test_family_filter_and_flat_params_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_benchmark_project(root, modes=("harmonized",))
            out_json = root / "family_bench.json"

            proc = _run_benchmark_cli(
                [
                    "--project-root",
                    str(root),
                    "--families",
                    "bagging_ensemble",
                    "--preprocess",
                    "pca",
                    "--pca-components",
                    "4",
                    "--params-json",
                    json.dumps({"n_estimators": 8}),
                    "--skip-head-val",
                    "--output",
                    str(out_json),
                ],
                cwd=tmp,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stderr}")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["metadata"]["models"],
                ["extra_trees", "random_forest"],
            )
            self.assertEqual(len(payload["runs"]), 2)
            for run in payload["runs"]:
                self.assertEqual(run["model_family"], "bagging_ensemble")
                self.assertEqual(run["model_params"], {"n_estimators": 8})
                self.assertEqual(run["preprocess"], "pca")
                self.assertEqual(run["pca_components"], 4)


if __name__ == "__main__":
    unittest.main()
