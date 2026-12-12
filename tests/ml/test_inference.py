from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import (
    align_face_eyes,
    build_raw_post_transform,
    crop_to_tensor,
    crop_with_margin,
    harmonize,
)
from src.ml.artifacts import (
    ArtifactBundle,
    ArtifactCompatibilityError,
    default_label_map,
    save_artifact,
)
from src.ml.data import CLASS_NAMES
from src.ml.ensembles import BaseModelSpec, SoftVotingEnsemble
from src.ml.inference import (
    ClassicalFERPredictor,
    blend_probabilities,
    extract_embeddings_batch,
    parse_logit_bias,
    prepare_face_tensors,
)
from src.ml.postprocess import PostprocessPipeline
from src.model_loader import build_head, predict_probs_batch


class TestBlendProbabilitiesAndBiasParsing(unittest.TestCase):
    def test_blend_probabilities_exact_endpoints_and_midpoint(self) -> None:
        ml_probs = np.array(
            [
                [0.70, 0.10, 0.05, 0.05, 0.05, 0.03, 0.02],
                [0.10, 0.20, 0.30, 0.10, 0.10, 0.10, 0.10],
            ],
            dtype=np.float64,
        )
        dl_probs = np.array(
            [
                [0.10, 0.05, 0.05, 0.50, 0.20, 0.05, 0.05],
                [0.20, 0.10, 0.10, 0.20, 0.20, 0.10, 0.10],
            ],
            dtype=np.float64,
        )

        # Weight 1.0 -> exact ML probabilities
        only_ml = blend_probabilities(ml_probs, dl_probs, ml_weight=1.0)
        self.assertEqual(only_ml.dtype, np.float64)
        np.testing.assert_allclose(only_ml, ml_probs, atol=1e-15)

        # Weight 0.0 -> exact DL probabilities
        only_dl = blend_probabilities(ml_probs, dl_probs, ml_weight=0.0)
        self.assertEqual(only_dl.dtype, np.float64)
        np.testing.assert_allclose(only_dl, dl_probs, atol=1e-15)

        # Weight 0.5 -> exact arithmetic mean of normalized distributions
        mid = blend_probabilities(ml_probs, dl_probs, ml_weight=0.5)
        expected_mid = np.array(
            [
                [0.40, 0.075, 0.05, 0.275, 0.125, 0.04, 0.035],
                [0.15, 0.15, 0.20, 0.15, 0.15, 0.10, 0.10],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(mid, expected_mid, atol=1e-12)
        np.testing.assert_allclose(mid.sum(axis=1), np.ones(2), atol=1e-12)

        # Unnormalized non-negative inputs are normalized before blending
        scaled_ml = ml_probs * 5.0
        scaled_dl = dl_probs * 2.0
        mid_scaled = blend_probabilities(scaled_ml, scaled_dl, ml_weight=0.5)
        np.testing.assert_allclose(mid_scaled, expected_mid, atol=1e-12)

    def test_blend_probabilities_rejects_invalid_weights_and_arrays(self) -> None:
        valid = np.full((2, 7), 1.0 / 7.0, dtype=np.float64)
        for bad_weight in (-0.1, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
            with self.assertRaises(ValueError, msg=f"Should reject ml_weight={bad_weight!r}"):
                blend_probabilities(valid, valid, ml_weight=bad_weight)  # type: ignore[arg-type]

        # Shape mismatch
        with self.assertRaises(ValueError):
            blend_probabilities(valid, np.full((3, 7), 1.0 / 7.0))
        with self.assertRaises(ValueError):
            blend_probabilities(valid, np.full((2, 5), 0.2))

        # Non-finite, negative, or zero-sum rows
        bad_nan = valid.copy()
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            blend_probabilities(bad_nan, valid, ml_weight=0.5)

        bad_neg = valid.copy()
        bad_neg[0, 1] = -0.05
        with self.assertRaises(ValueError):
            blend_probabilities(valid, bad_neg, ml_weight=0.5)

        bad_zero = valid.copy()
        bad_zero[1, :] = 0.0
        with self.assertRaises(ValueError):
            blend_probabilities(bad_zero, valid, ml_weight=0.5)

    def test_parse_logit_bias_mapping_sequence_and_validation(self) -> None:
        self.assertIsNone(parse_logit_bias(None, CLASS_NAMES))

        from_map = parse_logit_bias({"disgust": 0.75, "fear": -0.25}, CLASS_NAMES)
        assert from_map is not None
        np.testing.assert_allclose(from_map, [0.0, 0.75, -0.25, 0.0, 0.0, 0.0, 0.0], atol=1e-12)

        from_seq = parse_logit_bias([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], CLASS_NAMES)
        assert from_seq is not None
        np.testing.assert_allclose(from_seq, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], atol=1e-12)

        with self.assertRaises(ValueError):
            parse_logit_bias({"unknown_emotion": 0.5}, CLASS_NAMES)
        with self.assertRaises(ValueError):
            parse_logit_bias([0.1, 0.2], CLASS_NAMES)
        with self.assertRaises(ValueError):
            parse_logit_bias({"disgust": True}, CLASS_NAMES)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            parse_logit_bias({"disgust": float("nan")}, CLASS_NAMES)


class TestEmbeddingExtractionAndPreprocessingParity(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
        )
        self.post_tf = build_raw_post_transform(self.cfg)

    def test_extract_embeddings_batch_raw_and_l2_normalized(self) -> None:
        torch.manual_seed(7)
        backbone = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(3 * 16 * 16, 12),
        )
        backbone.eval()
        batch = torch.randn(4, 3, 16, 16)

        raw = extract_embeddings_batch(backbone, batch, l2_norm=False)
        self.assertEqual(raw.shape, (4, 12))
        self.assertEqual(raw.dtype, np.float32)

        with torch.inference_mode():
            expected_raw = backbone(batch).float().numpy()
        np.testing.assert_allclose(raw, expected_raw, atol=1e-6)

        normed = extract_embeddings_batch(backbone, batch, l2_norm=True)
        self.assertEqual(normed.shape, (4, 12))
        self.assertEqual(normed.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(normed, axis=1), np.ones(4), atol=1e-5)

        expected_normed = expected_raw / np.linalg.norm(expected_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(normed, expected_normed, atol=1e-6)

    def test_prepare_face_tensors_matches_crop_to_tensor_across_all_modes(self) -> None:
        # Non-uniform synthetic image so alignment/crops produce distinct tensors
        rng = np.random.default_rng(123)
        arr = rng.integers(0, 255, size=(300, 320, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")

        margin = float(self.cfg.get("crop_margin", 0.15))
        crop_fraction = float(self.cfg.get("harmonize_crop_fraction", 0.7593))
        box = (60, 50, 140, 150)
        eyes = (
            np.array([105.0, 105.0], dtype=np.float32),
            np.array([165.0, 112.0], dtype=np.float32),
        )

        # 1. Eye-aligned face detection
        boxes_eye, batch_eye = prepare_face_tensors(
            pil_img,
            [(box, eyes)],
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
        )
        self.assertEqual(boxes_eye, [box])
        self.assertEqual(tuple(batch_eye.shape), (1, 3, 224, 224))
        expected_eye = crop_to_tensor(
            pil_img,
            box,
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
            eyes=eyes,
        ).unsqueeze(0)
        expected_eye_direct = self.post_tf(align_face_eyes(pil_img, eyes[0], eyes[1])).unsqueeze(0)
        self.assertTrue(torch.allclose(batch_eye, expected_eye, atol=1e-6))
        self.assertTrue(torch.allclose(batch_eye, expected_eye_direct, atol=1e-6))

        # 2. Box-only detection (eyes=None)
        boxes_box, batch_box = prepare_face_tensors(
            pil_img,
            [(box, None)],
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
        )
        self.assertEqual(boxes_box, [box])
        expected_box = crop_to_tensor(
            pil_img,
            box,
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
            eyes=None,
        ).unsqueeze(0)
        expected_box_direct = self.post_tf(
            harmonize(crop_with_margin(pil_img, box, margin=margin), crop_fraction=1.0)
        ).unsqueeze(0)
        self.assertTrue(torch.allclose(batch_box, expected_box, atol=1e-6))
        self.assertTrue(torch.allclose(batch_box, expected_box_direct, atol=1e-6))

        # 3. No-face fallback -> center-crop harmonize
        boxes_none, batch_none = prepare_face_tensors(
            pil_img,
            [],
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
        )
        self.assertEqual(boxes_none, [])
        self.assertEqual(tuple(batch_none.shape), (1, 3, 224, 224))
        expected_none = crop_to_tensor(
            pil_img,
            None,
            self.post_tf,
            crop_margin=margin,
            crop_fraction=crop_fraction,
            eyes=None,
        ).unsqueeze(0)
        expected_none_direct = self.post_tf(
            harmonize(pil_img, crop_fraction=crop_fraction)
        ).unsqueeze(0)
        self.assertTrue(torch.allclose(batch_none, expected_none, atol=1e-6))
        self.assertTrue(torch.allclose(batch_none, expected_none_direct, atol=1e-6))


def _make_synthetic_embeddings(seed: int = 31, dim: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = (18, 12, 12, 24, 18, 15, 12)
    centers = rng.normal(loc=0.0, scale=2.5, size=(7, dim))
    xs, ys = [], []
    for cls, count in enumerate(counts):
        xs.append((centers[cls] + 0.7 * rng.normal(size=(count, dim))).astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


class _CountingBackbone(torch.nn.Module):
    def __init__(self, in_dim: int = 3 * 224 * 224, out_dim: int = 16) -> None:
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.proj = torch.nn.Linear(in_dim, out_dim)
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        return self.proj(self.flatten(x))


class TestClassicalFERPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
        )
        self.post_tf = build_raw_post_transform(self.cfg)
        self.dim = 16
        self.x, self.y = _make_synthetic_embeddings(seed=41, dim=self.dim)
        self.specs = (
            BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(name="logreg_l2", model_name="logistic_regression", preprocess="l2"),
        )
        self.ensemble = SoftVotingEnsemble(
            self.specs, weights=[0.5, 0.5], seed=42
        ).fit(self.x, self.y)
        self.post = PostprocessPipeline(method="temperature+logit_bias").fit(
            self.ensemble.predict_proba(self.x), self.y
        )
        self.bundle = ArtifactBundle(
            estimator=self.ensemble,
            postprocess=self.post,
            metadata={
                "artifact_type": "soft_voting_ensemble",
                "model_name": "soft_voting_ensemble",
                "rafdb_mode": "harmonized",
                "embedding_dim": self.dim,
                "preprocess": "heterogeneous",
                "pca_components": None,
                "base_models": [s.to_dict() for s in self.specs],
                "label_map": default_label_map(),
                "seed": 42,
            },
        )

    def test_from_artifact_missing_corrupted_and_incompatible_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_art = root / "does_not_exist.joblib"
            with self.assertRaises(FileNotFoundError) as ctx:
                ClassicalFERPredictor.from_artifact(missing_art)
            self.assertIn("scripts/ml_train.py", str(ctx.exception))

            art_path = root / "best_ensemble.joblib"
            _, man_path = save_artifact(self.bundle, art_path)

            # Valid load with matching expectations
            predictor = ClassicalFERPredictor.from_artifact(
                art_path,
                expected_label_map=default_label_map(),
                expected_mode="harmonized",
                expected_embedding_dim=self.dim,
                expected_preprocess="heterogeneous",
            )
            self.assertEqual(predictor.model_name, "soft_voting_ensemble")
            self.assertEqual(predictor.embedding_dim, self.dim)
            self.assertFalse(predictor.apply_input_l2_norm)

            # Metadata incompatibility -> ArtifactCompatibilityError
            with self.assertRaises(ArtifactCompatibilityError):
                ClassicalFERPredictor.from_artifact(art_path, expected_embedding_dim=1024)
            with self.assertRaises(ArtifactCompatibilityError):
                ClassicalFERPredictor.from_artifact(art_path, expected_mode="raw")
            with self.assertRaises(ArtifactCompatibilityError):
                ClassicalFERPredictor.from_artifact(art_path, expected_preprocess="l2")

            # Corrupted artifact bytes -> ArtifactCompatibilityError
            corrupt_art = root / "corrupt.joblib"
            corrupt_art.write_bytes(art_path.read_bytes() + b"corrupted")
            corrupt_man = root / "corrupt.meta.json"
            corrupt_man.write_text(man_path.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(ArtifactCompatibilityError):
                ClassicalFERPredictor.from_artifact(corrupt_art)

            # Missing manifest -> FileNotFoundError with ml_train hint
            man_path.unlink()
            with self.assertRaises(FileNotFoundError) as man_ctx:
                ClassicalFERPredictor.from_artifact(art_path)
            self.assertIn("scripts/ml_train.py", str(man_ctx.exception))

    def test_l2_normalization_parity_no_double_norm_and_bare_estimator_support(self) -> None:
        # 1. Pipeline with internal L2 Normalizer: predictor must NOT double-normalize
        l2_spec = BaseModelSpec(name="lr_l2", model_name="logistic_regression", preprocess="l2")
        l2_pipe = l2_spec.build_pipeline(seed=42, y_train=self.y).fit(self.x, self.y)
        l2_bundle = ArtifactBundle(
            estimator=l2_pipe,
            metadata={
                "artifact_type": "standalone",
                "model_name": "logistic_regression",
                "rafdb_mode": "harmonized",
                "embedding_dim": self.dim,
                "preprocess": "l2",
                "base_models": [l2_spec.to_dict()],
                "label_map": default_label_map(),
            },
        )
        pipe_predictor = ClassicalFERPredictor(l2_bundle)
        self.assertFalse(pipe_predictor.apply_input_l2_norm)
        query = self.x[:10] * 3.7  # non-unit raw scale
        np.testing.assert_allclose(
            pipe_predictor.predict_proba_from_embeddings(query),
            l2_bundle.predict_proba(query),
            atol=1e-12,
        )

        # Reject explicit double L2 normalization on pipeline that already applies L2
        with self.assertRaises(ArtifactCompatibilityError):
            ClassicalFERPredictor(l2_bundle, l2_normalize_inputs=True)

        # Reject explicit L2 normalization on raw/heterogeneous artifacts
        with self.assertRaises(ArtifactCompatibilityError):
            ClassicalFERPredictor(self.bundle, l2_normalize_inputs=True)

        # 2. Bare standalone estimator trained on pre-L2-normalized embeddings with manifest preprocess='l2'
        x_l2 = Normalizer(norm="l2").fit_transform(self.x)
        bare_clf = LogisticRegression(max_iter=500, random_state=42).fit(x_l2, self.y)
        bare_bundle = ArtifactBundle(
            estimator=bare_clf,
            metadata={
                "artifact_type": "standalone",
                "model_name": "logistic_regression",
                "rafdb_mode": "harmonized",
                "embedding_dim": self.dim,
                "preprocess": "l2",
                "label_map": default_label_map(),
            },
        )
        bare_predictor = ClassicalFERPredictor(bare_bundle)
        self.assertTrue(bare_predictor.apply_input_l2_norm)
        # Passing raw unnormalized query produces exact parity with pre-normalized query
        expected_bare = bare_clf.predict_proba(Normalizer(norm="l2").transform(query))
        np.testing.assert_allclose(
            bare_predictor.predict_proba_from_embeddings(query),
            expected_bare,
            atol=1e-6,
        )

    def test_bare_sklearn_tree_ensemble_with_l2_preprocess_applies_external_l2_norm(self) -> None:
        x_l2 = Normalizer(norm="l2").fit_transform(self.x)
        query = self.x[:10] * 4.5  # non-unit raw scale

        for model_name, clf in (
            ("random_forest", RandomForestClassifier(n_estimators=10, random_state=42)),
            ("extra_trees", ExtraTreesClassifier(n_estimators=10, random_state=42)),
        ):
            clf.fit(x_l2, self.y)
            self.assertTrue(hasattr(clf, "estimators_"))
            tree_bundle = ArtifactBundle(
                estimator=clf,
                metadata={
                    "artifact_type": "standalone",
                    "model_name": model_name,
                    "rafdb_mode": "harmonized",
                    "embedding_dim": self.dim,
                    "preprocess": "l2",
                    "label_map": default_label_map(),
                },
            )
            auto_predictor = ClassicalFERPredictor(tree_bundle)
            self.assertTrue(auto_predictor.apply_input_l2_norm, msg=model_name)

            explicit_predictor = ClassicalFERPredictor(tree_bundle, l2_normalize_inputs=True)
            self.assertTrue(explicit_predictor.apply_input_l2_norm, msg=model_name)

            expected = clf.predict_proba(Normalizer(norm="l2").transform(query))
            np.testing.assert_allclose(
                auto_predictor.predict_proba_from_embeddings(query),
                expected,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                explicit_predictor.predict_proba_from_embeddings(query),
                expected,
                atol=1e-6,
            )

    def test_monotonic_logit_bias_shifts_and_normalized_rows(self) -> None:
        predictor = ClassicalFERPredictor(self.bundle)
        # Mix samples across classes and midpoints so probabilities lie strictly inside (0, 1)
        rng = np.random.default_rng(101)
        query = np.vstack(
            [
                self.x[::9],
                0.5 * (self.x[:8] + self.x[18:26]),
                rng.normal(scale=0.5, size=(6, self.dim)).astype(np.float32),
            ]
        )

        base_probs = predictor.predict_proba_from_embeddings(
            query, apply_artifact_postprocess=True
        )
        self.assertEqual(base_probs.shape, (query.shape[0], 7))
        np.testing.assert_allclose(base_probs.sum(axis=1), np.ones(query.shape[0]), atol=1e-12)
        self.assertTrue(np.all(base_probs >= 0.0))

        # Monotonically increasing bias for 'disgust' (index 1) increases target probability
        disgust_idx = CLASS_NAMES.index("disgust")
        prev_col = base_probs[:, disgust_idx]
        for delta in (0.5, 1.5, 3.0):
            shifted = predictor.predict_proba_from_embeddings(
                query,
                extra_logit_bias={"disgust": delta},
                apply_artifact_postprocess=True,
            )
            np.testing.assert_allclose(
                shifted.sum(axis=1), np.ones(query.shape[0]), atol=1e-12
            )
            self.assertTrue(np.all(shifted[:, disgust_idx] >= prev_col - 1e-12))
            interior = (prev_col > 1e-9) & (prev_col < 1.0 - 1e-9)
            self.assertTrue(np.any(interior))
            self.assertTrue(np.all(shifted[interior, disgust_idx] > prev_col[interior]))
            prev_col = shifted[:, disgust_idx]

        # Negative bias monotonically decreases target probability
        neg_shifted = predictor.predict_proba_from_embeddings(
            query,
            extra_logit_bias={"disgust": -2.0},
            apply_artifact_postprocess=True,
        )
        interior_base = (base_probs[:, disgust_idx] > 1e-9) & (
            base_probs[:, disgust_idx] < 1.0 - 1e-9
        )
        self.assertTrue(
            np.all(neg_shifted[interior_base, disgust_idx] < base_probs[interior_base, disgust_idx])
        )

    def test_single_backbone_pass_ml_dl_blending_and_dl_l2_norm_parity(self) -> None:
        torch.manual_seed(99)
        backbone = _CountingBackbone(in_dim=3 * 224 * 224, out_dim=self.dim)
        backbone.eval()
        dl_head = build_head("mlp", in_dim=self.dim, hidden_dim=8, num_classes=7, dropout=0.1)
        dl_head.eval()
        dl_bias = np.array([0.25, 0.25, 0.25, 0.5, 0.0, 0.0, 0.0], dtype=np.float32)

        batch = torch.randn(3, 3, 224, 224)
        predictor = ClassicalFERPredictor(self.bundle)

        # Reference DL probabilities from src/model_loader.py:predict_probs_batch
        ref_dl_l2 = predict_probs_batch(
            backbone, dl_head, batch, l2_norm=True, logit_bias=dl_bias
        )
        ref_dl_raw = predict_probs_batch(
            backbone, dl_head, batch, l2_norm=False, logit_bias=dl_bias
        )

        # Reset call counter and verify strictly ONE backbone forward pass per blend call
        backbone.call_count = 0
        p_ml_only = predictor.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=True,
            dl_logit_bias=dl_bias,
            ml_weight=1.0,
        )
        self.assertEqual(backbone.call_count, 1)

        backbone.call_count = 0
        p_dl_only_l2 = predictor.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=True,
            dl_logit_bias=dl_bias,
            ml_weight=0.0,
        )
        self.assertEqual(backbone.call_count, 1)
        np.testing.assert_allclose(p_dl_only_l2, ref_dl_l2, atol=1e-6)

        backbone.call_count = 0
        p_dl_only_raw = predictor.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=False,
            dl_logit_bias=dl_bias,
            ml_weight=0.0,
        )
        self.assertEqual(backbone.call_count, 1)
        np.testing.assert_allclose(p_dl_only_raw, ref_dl_raw, atol=1e-6)

        backbone.call_count = 0
        p_blend = predictor.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=True,
            dl_logit_bias=dl_bias,
            ml_weight=0.5,
        )
        self.assertEqual(backbone.call_count, 1)
        np.testing.assert_allclose(p_blend, 0.5 * p_ml_only + 0.5 * p_dl_only_l2, atol=1e-12)
        np.testing.assert_allclose(p_blend.sum(axis=1), np.ones(3), atol=1e-12)

        # Missing dl_head with ml_weight < 1.0 raises ValueError
        with self.assertRaises(ValueError):
            predictor.predict_proba_batch(backbone, batch, dl_head=None, ml_weight=0.5)

    def test_predict_image_with_detections_and_no_face_fallback(self) -> None:
        torch.manual_seed(11)
        backbone = _CountingBackbone(in_dim=3 * 224 * 224, out_dim=self.dim)
        backbone.eval()
        predictor = ClassicalFERPredictor(self.bundle)

        rng = np.random.default_rng(77)
        pil_img = Image.fromarray(rng.integers(0, 255, size=(240, 260, 3), dtype=np.uint8))
        box = (40, 30, 120, 130)
        eyes = (
            np.array([80.0, 80.0], dtype=np.float32),
            np.array([125.0, 85.0], dtype=np.float32),
        )

        res_det = predictor.predict_image(
            pil_img,
            backbone,
            self.post_tf,
            detector=lambda _rgb: [(box, eyes)],
        )
        self.assertFalse(res_det["used_fallback"])
        self.assertEqual(res_det["boxes"], [box])
        self.assertEqual(res_det["probabilities"].shape, (1, 7))
        np.testing.assert_allclose(res_det["probabilities"].sum(axis=1), [1.0], atol=1e-12)
        self.assertEqual(len(res_det["predictions"]), 1)
        self.assertEqual(res_det["predictions"][0]["box"], box)

        res_fb = predictor.predict_image(
            pil_img,
            backbone,
            self.post_tf,
            detector=lambda _rgb: [],
        )
        self.assertTrue(res_fb["used_fallback"])
        self.assertEqual(res_fb["boxes"], [])
        self.assertEqual(res_fb["probabilities"].shape, (1, 7))
        self.assertIsNone(res_fb["predictions"][0]["box"])


if __name__ == "__main__":
    unittest.main()
