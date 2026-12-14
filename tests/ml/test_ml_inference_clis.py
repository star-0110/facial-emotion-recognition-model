from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import (
    build_raw_post_transform,
    crop_to_tensor,
    detect_faces_with_eyes,
    open_webcam,
)
from src.ml.artifacts import ArtifactBundle, default_label_map, save_artifact
from src.ml.data import CLASS_NAMES
from src.ml.ensembles import BaseModelSpec, SoftVotingEnsemble
from src.ml.inference import ClassicalFERPredictor
from src.ml.postprocess import PostprocessPipeline
from src.model_loader import build_head


class _TinyBackbone(torch.nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.proj = torch.nn.Linear(3 * 224 * 224, out_dim)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.proj(self.flatten(x))


def _build_temp_artifact(
    root: Path,
    *,
    dim: int = 16,
    rafdb_mode: str = "harmonized",
    filename: str = "best_ensemble.joblib",
) -> Path:
    rng = np.random.default_rng(73)
    counts = (18, 12, 12, 24, 18, 15, 12)
    centers = rng.normal(loc=0.0, scale=2.0, size=(7, dim))
    xs, ys = [], []
    for cls, count in enumerate(counts):
        xs.append((centers[cls] + 0.7 * rng.normal(size=(count, dim))).astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    x = np.vstack(xs)
    y = np.concatenate(ys)

    specs = (
        BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw"),
        BaseModelSpec(name="logreg_l2", model_name="logistic_regression", preprocess="l2"),
    )
    ens = SoftVotingEnsemble(specs, weights=[0.5, 0.5], seed=42).fit(x, y)
    post = PostprocessPipeline(method="temperature+logit_bias").fit(ens.predict_proba(x), y)
    bundle = ArtifactBundle(
        estimator=ens,
        postprocess=post,
        metadata={
            "artifact_type": "soft_voting_ensemble",
            "model_name": "soft_voting_ensemble",
            "rafdb_mode": rafdb_mode,
            "embedding_dim": dim,
            "preprocess": "heterogeneous",
            "pca_components": None,
            "base_models": [s.to_dict() for s in specs],
            "label_map": default_label_map(),
            "seed": 42,
        },
    )
    art_path = root / filename
    save_artifact(bundle, art_path)
    return art_path


def _write_test_config(root: Path) -> Path:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["preprocess_mode"] = "harmonized"
    cfg["outputs_dir"] = str(root / "outputs")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_map.json").write_text(
        json.dumps(default_label_map(), indent=2), encoding="utf-8"
    )
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


class TestMLPredictImageCLI(unittest.TestCase):
    def test_predict_image_cli_end_to_end_json_blend_and_errors(self) -> None:
        import scripts.ml_predict_image as pred_cli

        # Preprocessing utility parity with PR #1 scripts
        self.assertIs(pred_cli.crop_to_tensor, crop_to_tensor)
        self.assertIs(pred_cli.detect_faces_with_eyes, detect_faces_with_eyes)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_path = _build_temp_artifact(root, dim=16)
            cfg_path = _write_test_config(root)

            img_path = root / "sample.png"
            rng = np.random.default_rng(19)
            Image.fromarray(rng.integers(0, 255, size=(240, 260, 3), dtype=np.uint8)).save(img_path)

            torch.manual_seed(5)
            backbone = _TinyBackbone(out_dim=16).eval()
            dl_head = build_head("mlp", in_dim=16, hidden_dim=8, num_classes=7, dropout=0.1).eval()
            head_meta = {"arch": "mlp", "l2_normalize": True}

            box = (40, 30, 120, 130)
            eyes = (
                np.array([80.0, 80.0], dtype=np.float32),
                np.array([125.0, 85.0], dtype=np.float32),
            )

            # 1. Pure classical ML with --json
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    pred_cli,
                    "load_backbone_and_optional_dl_head",
                    return_value=(backbone, None, None),
                ),
                mock.patch.object(
                    pred_cli,
                    "detect_faces_with_eyes",
                    return_value=[(box, eyes)],
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["mode"], "classical_ml")
            self.assertAlmostEqual(payload["ml_weight"], 1.0)
            self.assertFalse(payload["used_fallback"])
            self.assertEqual(len(payload["predictions"]), 1)
            prob_sum = sum(payload["predictions"][0]["probabilities"].values())
            self.assertAlmostEqual(prob_sum, 1.0, places=6)

            # 2. ML+DL blend with --blend-dl --ml-weight 0.5 and --logit-bias-json
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    pred_cli,
                    "load_backbone_and_optional_dl_head",
                    return_value=(backbone, dl_head, head_meta),
                ),
                mock.patch.object(
                    pred_cli,
                    "detect_faces_with_eyes",
                    return_value=[],  # test center-crop fallback too
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--blend-dl",
                        "--ml-weight",
                        "0.5",
                        "--logit-bias-json",
                        json.dumps({"disgust": 1.0}),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr.getvalue())
            blend_payload = json.loads(stdout.getvalue())
            self.assertEqual(blend_payload["mode"], "ml_dl_blend")
            self.assertAlmostEqual(blend_payload["ml_weight"], 0.5)
            self.assertTrue(blend_payload["used_fallback"])
            self.assertAlmostEqual(
                sum(blend_payload["predictions"][0]["probabilities"].values()), 1.0, places=6
            )

            # 3. Missing artifact -> clean non-zero exit with helpful stderr message
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc_missing_art = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(root / "missing.joblib"),
                        "--config",
                        str(cfg_path),
                    ]
                )
            self.assertNotEqual(rc_missing_art, 0)
            self.assertIn("scripts/ml_train.py", stderr.getvalue())

            # 4. Missing image -> clean non-zero exit
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc_missing_img = pred_cli.main(
                    [
                        str(root / "no_such_image.png"),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                    ]
                )
            self.assertNotEqual(rc_missing_img, 0)
            self.assertIn("not found", stderr.getvalue().lower())

            # 5. Invalid --ml-weight without --blend-dl -> clean non-zero exit
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc_bad_weight = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--ml-weight",
                        "0.5",
                    ]
                )
            self.assertNotEqual(rc_bad_weight, 0)
            self.assertIn("--blend-dl", stderr.getvalue())

    def test_predict_image_json_redirects_backbone_loader_stdout_to_stderr(self) -> None:
        import scripts.ml_predict_image as pred_cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_path = _build_temp_artifact(root, dim=16)
            cfg_path = _write_test_config(root)
            img_path = root / "sample.png"
            rng = np.random.default_rng(23)
            Image.fromarray(rng.integers(0, 255, size=(180, 180, 3), dtype=np.uint8)).save(img_path)

            torch.manual_seed(9)
            backbone = _TinyBackbone(out_dim=16).eval()

            def _noisy_loader(*_args, **_kwargs):
                print("Loading DINOv3 backbone from checkpoint...")
                print("Resolved device: cpu")
                print("Backbone ready.")
                return backbone, None, None

            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    pred_cli,
                    "load_backbone_and_optional_dl_head",
                    side_effect=_noisy_loader,
                ),
                mock.patch.object(
                    pred_cli,
                    "detect_faces_with_eyes",
                    return_value=[],
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["mode"], "classical_ml")
            self.assertIn("Loading DINOv3 backbone", stderr.getvalue())

    def test_all_inference_clis_reject_mismatched_rafdb_preprocess_mode(self) -> None:
        import app.live_fer_ml as live_ml
        import scripts.ml_eval_webcam as eval_cli
        import scripts.ml_predict_image as pred_cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)  # preprocess_mode: "harmonized"
            img_path = root / "sample.png"
            rng = np.random.default_rng(31)
            Image.fromarray(rng.integers(0, 255, size=(120, 120, 3), dtype=np.uint8)).save(img_path)
            eval_dir = root / "webcam_eval"
            (eval_dir / "anger").mkdir(parents=True)
            Image.fromarray(rng.integers(0, 255, size=(120, 120, 3), dtype=np.uint8)).save(
                eval_dir / "anger" / "img0.png"
            )

            for bad_mode in ("raw", "degraded"):
                bad_art = _build_temp_artifact(
                    root,
                    dim=16,
                    rafdb_mode=bad_mode,
                    filename=f"model_{bad_mode}.joblib",
                )

                # 1. ml_predict_image
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    rc_pred = pred_cli.main(
                        [str(img_path), "--artifact", str(bad_art), "--config", str(cfg_path)]
                    )
                self.assertNotEqual(rc_pred, 0, msg=f"ml_predict_image accepted mode={bad_mode}")
                self.assertIn("mode mismatch", stderr.getvalue().lower())

                # 2. ml_eval_webcam
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    rc_eval = eval_cli.main(
                        [
                            "--artifact",
                            str(bad_art),
                            "--config",
                            str(cfg_path),
                            "--eval-dir",
                            str(eval_dir),
                        ]
                    )
                self.assertNotEqual(rc_eval, 0, msg=f"ml_eval_webcam accepted mode={bad_mode}")
                self.assertIn("mode mismatch", stderr.getvalue().lower())

                # 3. live_fer_ml
                stderr = io.StringIO()
                with (
                    mock.patch.object(live_ml, "open_webcam") as mock_cam,
                    redirect_stderr(stderr),
                ):
                    rc_live = live_ml.main(
                        ["--artifact", str(bad_art), "--config", str(cfg_path)]
                    )
                self.assertNotEqual(rc_live, 0, msg=f"live_fer_ml accepted mode={bad_mode}")
                self.assertIn("mode mismatch", stderr.getvalue().lower())
                mock_cam.assert_not_called()


class TestMLEvalWebcamCLI(unittest.TestCase):
    def test_eval_webcam_cli_end_to_end_metrics_json_blend_and_errors(self) -> None:
        import scripts.ml_eval_webcam as eval_cli

        self.assertIs(eval_cli.crop_to_tensor, crop_to_tensor)
        self.assertIs(eval_cli.detect_faces_with_eyes, detect_faces_with_eyes)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_path = _build_temp_artifact(root, dim=16)
            cfg_path = _write_test_config(root)

            eval_dir = root / "webcam_eval"
            rng = np.random.default_rng(29)
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                cls_dir = eval_dir / cls_name
                cls_dir.mkdir(parents=True)
                for img_i in range(2):
                    arr = rng.integers(0, 255, size=(160, 160, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(cls_dir / f"img_{cls_idx}_{img_i}.png")

            torch.manual_seed(13)
            backbone = _TinyBackbone(out_dim=16).eval()
            dl_head = build_head("mlp", in_dim=16, hidden_dim=8, num_classes=7, dropout=0.1).eval()
            head_meta = {"arch": "mlp", "l2_normalize": True}

            # Alternate between detected face (picking largest of 2 boxes) and no-face fallback
            call_counter = {"n": 0}
            box_small = (10, 10, 40, 40)
            box_large = (20, 20, 100, 100)
            eyes_large = (
                np.array([50.0, 55.0], dtype=np.float32),
                np.array([90.0, 58.0], dtype=np.float32),
            )

            def fake_detect(_rgb: np.ndarray):
                call_counter["n"] += 1
                if call_counter["n"] % 3 == 0:
                    return []
                return [(box_small, None), (box_large, eyes_large)]

            # 1. Pure classical ML evaluation + --output-json
            out_json = root / "results" / "webcam_ml.json"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    eval_cli,
                    "load_backbone_and_optional_dl_head",
                    return_value=(backbone, None, None),
                ),
                mock.patch.object(
                    eval_cli,
                    "detect_faces_with_eyes",
                    side_effect=fake_detect,
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc = eval_cli.main(
                    [
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--eval-dir",
                        str(eval_dir),
                        "--batch-size",
                        "5",
                        "--output-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr.getvalue())
            self.assertTrue(out_json.is_file())
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "classical_ml")
            self.assertEqual(report["total_images"], 14)
            self.assertEqual(report["no_face_count"], 4)
            metrics = report["metrics"]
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
                self.assertIn(key, metrics)
            self.assertEqual(len(metrics["confusion_matrix"]), 7)
            self.assertEqual(len(metrics["confusion_matrix"][0]), 7)
            self.assertEqual(sum(sum(row) for row in metrics["confusion_matrix"]), 14)

            # 2. ML+DL blend evaluation (14 images / batch_size=7 -> strictly 2 backbone calls)
            backbone.calls = 0
            blend_json = root / "results" / "webcam_blend.json"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    eval_cli,
                    "load_backbone_and_optional_dl_head",
                    return_value=(backbone, dl_head, head_meta),
                ),
                mock.patch.object(
                    eval_cli,
                    "detect_faces_with_eyes",
                    return_value=[(box_large, eyes_large)],
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc_blend = eval_cli.main(
                    [
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--eval-dir",
                        str(eval_dir),
                        "--blend-dl",
                        "--ml-weight",
                        "0.5",
                        "--batch-size",
                        "7",
                        "--output-json",
                        str(blend_json),
                    ]
                )
            self.assertEqual(rc_blend, 0, msg=stderr.getvalue())
            self.assertEqual(backbone.calls, 2)
            blend_report = json.loads(blend_json.read_text(encoding="utf-8"))
            self.assertEqual(blend_report["mode"], "ml_dl_blend")
            self.assertAlmostEqual(blend_report["ml_weight"], 0.5)

            # 3. Missing artifact -> clean non-zero exit
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc_missing = eval_cli.main(
                    [
                        "--artifact",
                        str(root / "missing.joblib"),
                        "--config",
                        str(cfg_path),
                        "--eval-dir",
                        str(eval_dir),
                    ]
                )
            self.assertNotEqual(rc_missing, 0)
            self.assertIn("scripts/ml_train.py", stderr.getvalue())

            # 4. Empty eval directory -> clean non-zero exit with helpful message
            empty_dir = root / "empty_webcam_eval"
            empty_dir.mkdir()
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc_empty = eval_cli.main(
                    [
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--eval-dir",
                        str(empty_dir),
                    ]
                )
            self.assertNotEqual(rc_empty, 0)
            self.assertIn("no images", stderr.getvalue().lower())


class TestLiveFerMLHelpers(unittest.TestCase):
    def test_live_fer_ml_parity_args_tracking_processing_and_overlay(self) -> None:
        import app.live_fer_ml as live_ml

        # Shared preprocessing utility parity
        self.assertIs(live_ml.crop_to_tensor, crop_to_tensor)
        self.assertIs(live_ml.detect_faces_with_eyes, detect_faces_with_eyes)
        self.assertIs(live_ml.build_raw_post_transform, build_raw_post_transform)
        self.assertIs(live_ml.open_webcam, open_webcam)

        # CLI argument parser supports all required flags
        parser = live_ml.build_parser()
        parsed = parser.parse_args(
            [
                "--artifact",
                "outputs/ml/custom.joblib",
                "--config",
                "configs/config.yaml",
                "--blend-dl",
                "--ml-weight",
                "0.6",
                "--camera-index",
                "2",
                "--no-artifact-postprocess",
            ]
        )
        self.assertEqual(parsed.artifact, Path("outputs/ml/custom.joblib"))
        self.assertEqual(parsed.config, Path("configs/config.yaml"))
        self.assertTrue(parsed.blend_dl)
        self.assertAlmostEqual(parsed.ml_weight, 0.6)
        self.assertEqual(parsed.camera_index, 2)
        self.assertTrue(parsed.no_artifact_postprocess)

        # Mode label formatting
        ml_label = live_ml.format_mode_label("soft_voting_ensemble", blend_dl=False, ml_weight=1.0)
        self.assertIn("Classical ML", ml_label)
        self.assertIn("soft_voting_ensemble", ml_label)
        blend_label = live_ml.format_mode_label("soft_voting_ensemble", blend_dl=True, ml_weight=0.6)
        self.assertIn("Blend", blend_label)
        self.assertIn("60%", blend_label)
        self.assertIn("40%", blend_label)

        # Track EMA smoothing & expiry
        tracks = live_ml.update_tracks([], [(10, 10, 100, 100)], np.array([[0.8, 0.2]]))
        self.assertEqual(len(tracks), 1)
        tracks = live_ml.update_tracks(
            tracks, [(12, 12, 100, 100)], np.array([[0.2, 0.8]]), alpha=0.5
        )
        np.testing.assert_allclose(tracks[0].ema_probs, [0.5, 0.5])
        for _ in range(11):
            tracks = live_ml.update_tracks(tracks, [], np.empty((0, 2)), max_missed=10)
        self.assertEqual(len(tracks), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_path = _build_temp_artifact(root, dim=16)
            cfg_path = _write_test_config(root)
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            post_tf = build_raw_post_transform(cfg)
            predictor = ClassicalFERPredictor.from_artifact(art_path)

            torch.manual_seed(21)
            backbone = _TinyBackbone(out_dim=16).eval()
            dl_head = build_head("mlp", in_dim=16, hidden_dim=8, num_classes=7, dropout=0.1).eval()

            rng = np.random.default_rng(88)
            frame_bgr = rng.integers(20, 220, size=(360, 480, 3), dtype=np.uint8)
            box = (120, 80, 160, 160)
            eyes = (
                np.array([170.0, 130.0], dtype=np.float32),
                np.array([230.0, 135.0], dtype=np.float32),
            )

            # Single frame with face detected + ML+DL blend -> 1 backbone call
            backbone.calls = 0
            tracks_live, boxes, probs = live_ml.process_frame(
                frame_bgr,
                predictor,
                backbone,
                post_tf,
                [],
                crop_margin=0.15,
                crop_fraction=0.7593,
                detector=lambda _rgb: [(box, eyes)],
                dl_head=dl_head,
                dl_l2_norm=True,
                dl_logit_bias=None,
                ml_weight=0.5,
            )
            self.assertEqual(backbone.calls, 1)
            self.assertEqual(boxes, [box])
            self.assertEqual(probs.shape, (1, 7))
            np.testing.assert_allclose(probs.sum(axis=1), [1.0], atol=1e-12)
            self.assertEqual(len(tracks_live), 1)
            self.assertEqual(tracks_live[0].missed, 0)

            # Frame with no face -> zero backbone calls, missed incremented
            backbone.calls = 0
            tracks_after_miss, boxes_miss, probs_miss = live_ml.process_frame(
                frame_bgr,
                predictor,
                backbone,
                post_tf,
                tracks_live,
                crop_margin=0.15,
                crop_fraction=0.7593,
                detector=lambda _rgb: [],
            )
            self.assertEqual(backbone.calls, 0)
            self.assertEqual(boxes_miss, [])
            self.assertEqual(probs_miss.shape, (0, 7))
            self.assertEqual(tracks_after_miss[0].missed, 1)

            # Headless overlay rendering modifies frame cleanly
            display = frame_bgr.copy()
            rendered = live_ml.render_overlay(
                display,
                tracks_live,
                list(predictor.class_names),
                mode_label=blend_label,
                fps=24.5,
                status_msg="[s] save screenshot | [q / Esc / X] quit",
            )
            self.assertEqual(rendered.shape, frame_bgr.shape)
            self.assertEqual(rendered.dtype, frame_bgr.dtype)
            self.assertFalse(np.array_equal(rendered, frame_bgr))

            # Missing artifact exits cleanly before touching webcam
            stderr = io.StringIO()
            with (
                mock.patch.object(live_ml, "open_webcam") as mock_cam,
                redirect_stderr(stderr),
            ):
                rc_missing = live_ml.main(
                    [
                        "--artifact",
                        str(root / "missing.joblib"),
                        "--config",
                        str(cfg_path),
                    ]
                )
            self.assertNotEqual(rc_missing, 0)
            self.assertIn("scripts/ml_train.py", stderr.getvalue())
            mock_cam.assert_not_called()

    def test_cli_text_output_file_logit_bias_and_no_postprocess(self) -> None:
        import scripts.ml_predict_image as pred_cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_path = _build_temp_artifact(root, dim=16)
            cfg_path = _write_test_config(root)
            img_path = root / "face.png"
            rng = np.random.default_rng(55)
            Image.fromarray(rng.integers(0, 255, size=(180, 180, 3), dtype=np.uint8)).save(img_path)

            bias_file = root / "bias.json"
            bias_file.write_text(json.dumps({"fear": 1.5}), encoding="utf-8")

            torch.manual_seed(3)
            backbone = _TinyBackbone(out_dim=16).eval()
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    pred_cli,
                    "load_backbone_and_optional_dl_head",
                    return_value=(backbone, None, None),
                ),
                mock.patch.object(
                    pred_cli,
                    "detect_faces_with_eyes",
                    return_value=[],
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                rc = pred_cli.main(
                    [
                        str(img_path),
                        "--artifact",
                        str(art_path),
                        "--config",
                        str(cfg_path),
                        "--no-artifact-postprocess",
                        "--logit-bias-json",
                        str(bias_file),
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr.getvalue())
            out_text = stdout.getvalue()
            self.assertIn("No face detected", out_text)
            self.assertIn("Face 0:", out_text)
            self.assertIn("Classical ML", out_text)


if __name__ == "__main__":
    unittest.main()
