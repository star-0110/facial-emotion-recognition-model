import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import (
    SCHEMA_VERSION,
    ArtifactBundle,
    ArtifactCompatibilityError,
    default_label_map,
    load_artifact,
    save_artifact,
)
from src.ml.ensembles import BaseModelSpec, OOFStackingEnsemble, SoftVotingEnsemble
from src.ml.postprocess import PostprocessPipeline


def _make_dataset(seed: int = 17, dim: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = (21, 12, 12, 27, 21, 15, 12)
    centers = rng.normal(size=(7, dim))
    xs, ys = [], []
    for cls, count in enumerate(counts):
        xs.append((centers[cls] + 0.6 * rng.normal(size=(count, dim))).astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


class TestArtifactSerialization(unittest.TestCase):
    def test_round_trip_preserves_raw_and_postprocessed_predictions_and_manifest_schema(
        self,
    ) -> None:
        x, y = _make_dataset(seed=51, dim=12)
        specs = (
            BaseModelSpec(name="lda", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(
                name="logreg_mixup",
                model_name="logistic_regression",
                preprocess="l2",
                sampler="embedding_mixup",
            ),
        )
        stacker = OOFStackingEnsemble(specs, n_splits=3, seed=42).fit(x, y)
        raw_train_probs = stacker.predict_proba(x)
        post = PostprocessPipeline(method="temperature+logit_bias").fit(raw_train_probs, y)

        expected_label_map = json.loads(
            (PROJECT_ROOT / "outputs" / "label_map.json").read_text(encoding="utf-8")
        )
        self.assertEqual(default_label_map(), expected_label_map)

        bundle = ArtifactBundle(
            estimator=stacker,
            postprocess=post,
            metadata={
                "artifact_type": "oof_stacking_ensemble",
                "model_name": "oof_stacking_ensemble",
                "rafdb_mode": "harmonized",
                "embedding_dim": 12,
                "preprocess": "heterogeneous",
                "pca_components": None,
                "base_models": [s.to_dict() for s in specs],
                "label_map": expected_label_map,
                "cv_summary": {"macro_f1": 0.73},
                "head_val_summary": {"macro_f1": 0.72},
                "test_clean_summary": {"macro_f1": 0.74},
                "seed": 42,
            },
        )

        x_query = x[:14]
        orig_raw = bundle.predict_proba(x_query, apply_postprocess=False)
        orig_post = bundle.predict_proba(x_query, apply_postprocess=True)
        orig_pred = bundle.predict(x_query, apply_postprocess=True)

        with tempfile.TemporaryDirectory() as tmp:
            artifact_path = Path(tmp) / "best_ensemble.joblib"
            saved_artifact, saved_manifest = save_artifact(bundle, artifact_path)

            self.assertTrue(saved_artifact.is_file())
            self.assertTrue(saved_manifest.is_file())
            manifest = json.loads(saved_manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
            self.assertEqual(manifest["artifact_filename"], "best_ensemble.joblib")
            self.assertEqual(len(manifest["artifact_sha256"]), 64)
            self.assertEqual(manifest["label_map"], expected_label_map)
            self.assertIn("postprocess", manifest)
            self.assertIn("tuned_logit_bias", manifest["postprocess"])
            self.assertEqual(len(manifest["postprocess"]["tuned_logit_bias"]), 7)
            self.assertEqual(manifest["seed"], 42)
            self.assertEqual(manifest["cv_summary"]["macro_f1"], 0.73)
            self.assertEqual(manifest["head_val_summary"]["macro_f1"], 0.72)
            self.assertEqual(manifest["test_clean_summary"]["macro_f1"], 0.74)

            loaded = load_artifact(
                saved_artifact,
                expected_label_map=expected_label_map,
                expected_preprocess="heterogeneous",
                expected_mode="harmonized",
                expected_embedding_dim=12,
            )
            np.testing.assert_allclose(
                loaded.predict_proba(x_query, apply_postprocess=False),
                orig_raw,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                loaded.predict_proba(x_query, apply_postprocess=True),
                orig_post,
                atol=1e-12,
            )
            np.testing.assert_array_equal(
                loaded.predict(x_query, apply_postprocess=True),
                orig_pred,
            )

    def test_round_trip_standalone_and_soft_voting_without_postprocess(self) -> None:
        x, y = _make_dataset(seed=52, dim=10)
        spec = BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw")
        standalone = spec.build_pipeline(seed=42, y_train=y).fit(x, y)
        voting = SoftVotingEnsemble(
            (
                spec,
                BaseModelSpec(name="lr", model_name="logistic_regression", preprocess="l2"),
            ),
            weights=[0.7, 0.3],
            seed=42,
        ).fit(x, y)

        with tempfile.TemporaryDirectory() as tmp:
            for name, est, art_type, prep in (
                ("standalone", standalone, "standalone", "raw"),
                ("voting", voting, "soft_voting_ensemble", "heterogeneous"),
            ):
                bundle = ArtifactBundle(
                    estimator=est,
                    postprocess=None,
                    metadata={
                        "artifact_type": art_type,
                        "model_name": name,
                        "rafdb_mode": "harmonized",
                        "embedding_dim": 10,
                        "preprocess": prep,
                        "pca_components": None,
                        "base_models": [spec.to_dict()],
                        "label_map": default_label_map(),
                        "seed": 42,
                    },
                )
                art_path = Path(tmp) / f"{name}.joblib"
                save_artifact(bundle, art_path)
                loaded = load_artifact(art_path, expected_embedding_dim=10)
                np.testing.assert_allclose(
                    loaded.predict_proba(x[:8]),
                    bundle.predict_proba(x[:8]),
                    atol=1e-12,
                )

    def test_load_artifact_raises_compatibility_error_on_mismatches_and_corruption(
        self,
    ) -> None:
        x, y = _make_dataset(seed=53, dim=12)
        spec = BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw")
        est = spec.build_pipeline(seed=42, y_train=y).fit(x, y)
        bundle = ArtifactBundle(
            estimator=est,
            metadata={
                "artifact_type": "standalone",
                "model_name": "shrinkage_lda",
                "rafdb_mode": "harmonized",
                "embedding_dim": 12,
                "preprocess": "raw",
                "pca_components": None,
                "base_models": [spec.to_dict()],
                "label_map": default_label_map(),
                "seed": 42,
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            art_path = Path(tmp) / "model.joblib"
            _, man_path = save_artifact(bundle, art_path)

            # 1. Wrong label map order
            swapped_names = list(default_label_map()["names"])
            swapped_names[0], swapped_names[1] = swapped_names[1], swapped_names[0]
            swapped_lm = {
                "names": swapped_names,
                "label2id": {n: i for i, n in enumerate(swapped_names)},
                "id2label": {str(i): n for i, n in enumerate(swapped_names)},
            }
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, expected_label_map=swapped_lm)

            # 2. Wrong label map names
            renamed_names = ["angry", *default_label_map()["names"][1:]]
            renamed_lm = {
                "names": renamed_names,
                "label2id": {n: i for i, n in enumerate(renamed_names)},
                "id2label": {str(i): n for i, n in enumerate(renamed_names)},
            }
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, expected_label_map=renamed_lm)

            # 3. Wrong preprocess
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, expected_preprocess="l2")

            # 4. Wrong embedding dim
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, expected_embedding_dim=1024)

            # 5. Wrong mode
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, expected_mode="tightface")

            # 6. Runtime embedding dim mismatch on loaded bundle
            loaded = load_artifact(art_path)
            with self.assertRaises(ArtifactCompatibilityError):
                loaded.predict_proba(np.zeros((4, 8), dtype=np.float32))

            # 7. Unsupported schema_version in manifest
            raw_man = json.loads(man_path.read_text(encoding="utf-8"))
            bad_schema = dict(raw_man, schema_version="99.0")
            bad_schema_path = Path(tmp) / "bad_schema.meta.json"
            bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, manifest_path=bad_schema_path)

            # 8. Manifest/payload metadata tampering (manifest claims raw mode while payload has harmonized)
            tampered_man = dict(raw_man, rafdb_mode="raw")
            tampered_man_path = Path(tmp) / "tampered.meta.json"
            tampered_man_path.write_text(json.dumps(tampered_man), encoding="utf-8")
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path, manifest_path=tampered_man_path)

            # 9. Corrupted artifact bytes -> SHA-256 checksum mismatch
            corrupt_path = Path(tmp) / "corrupt.joblib"
            corrupt_path.write_bytes(art_path.read_bytes() + b"corrupted")
            corrupt_man_path = Path(tmp) / "corrupt.meta.json"
            corrupt_man_path.write_text(json.dumps(raw_man), encoding="utf-8")
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(corrupt_path, manifest_path=corrupt_man_path)

            # 10. Missing manifest
            man_path.unlink()
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifact(art_path)

    def test_prior_adjustment_artifact_exports_effective_bias_via_public_api(self) -> None:
        x, y = _make_dataset(seed=54, dim=10)
        spec = BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw")
        est = spec.build_pipeline(seed=42, y_train=y).fit(x, y)
        post = PostprocessPipeline(method="prior_adjustment", tau=1.0).fit(est.predict_proba(x), y)
        bundle = ArtifactBundle(
            estimator=est,
            postprocess=post,
            metadata={
                "artifact_type": "standalone",
                "model_name": "shrinkage_lda",
                "rafdb_mode": "harmonized",
                "embedding_dim": 10,
                "preprocess": "raw",
                "base_models": [spec.to_dict()],
                "label_map": default_label_map(),
            },
        )
        expected_bias = post.adjuster_.effective_bias()
        assert expected_bias is not None
        np.testing.assert_allclose(
            bundle.metadata["postprocess"]["tuned_logit_bias"],
            expected_bias,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
