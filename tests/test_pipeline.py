import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import yaml

from app.live_fer import EmotionSerialSender, update_tracks
from src.data.preprocess import (
    align_face_eyes,
    build_raw_post_transform,
    build_train_transform,
    build_transform,
    crop_to_tensor,
    crop_with_margin,
    degrade_hires,
    detect_faces_with_eyes,
    harmonize,
)
from src.model_loader import build_head, get_logit_bias_vector, load_head, predict_probs_batch, resolve_device


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPipeline(unittest.TestCase):
    """Minimal unit tests for preprocessing, label mapping, and face tracking."""

    def setUp(self) -> None:
        self.cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
        self.label_map = json.loads((PROJECT_ROOT / "outputs/label_map.json").read_text(encoding="utf-8"))

    def test_label_map_consistency(self) -> None:
        names = self.label_map["names"]
        self.assertEqual(len(names), 7)
        self.assertEqual(names, self.cfg["class_names"])
        for idx, name in enumerate(names):
            self.assertEqual(self.label_map["label2id"][name], idx)
            self.assertEqual(self.label_map["id2label"][str(idx)], name)

    def test_harmonize_sizes_and_mode(self) -> None:
        img_100 = Image.new("L", (100, 100), color=128)
        out_100 = harmonize(img_100)
        self.assertEqual(out_100.size, (100, 100))
        self.assertEqual(out_100.mode, "RGB")

        img_512 = Image.new("RGB", (512, 512), color=(10, 20, 30))
        out_512 = harmonize(img_512, crop_fraction=0.7593)
        self.assertEqual(out_512.size, (100, 100))
        self.assertEqual(out_512.mode, "RGB")

    def test_build_transform_output_shape(self) -> None:
        tf = build_transform(self.cfg)
        tensor = tf(Image.new("RGB", (320, 240), color=(120, 130, 140)))
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertFalse(torch.isnan(tensor).any())

        aligned_cfg = dict(self.cfg)
        aligned_cfg["preprocess_mode"] = "aligned"
        aligned_tensor = build_transform(aligned_cfg)(Image.new("RGB", (180, 180), color=(120, 130, 140)))
        self.assertEqual(tuple(aligned_tensor.shape), (3, 224, 224))
        self.assertEqual(aligned_tensor.dtype, torch.float32)

    def test_build_train_transform_presets_and_degrade(self) -> None:
        img = Image.new("RGB", (160, 160), color=(120, 150, 180))
        for preset in ("baseline", "geom_photo", "domain", "full"):
            for align_faces in (False, True):
                tf = build_train_transform(self.cfg, aug_preset=preset, align_faces=align_faces)
                out = tf(img)
                self.assertEqual(tuple(out.shape), (3, 224, 224))
                self.assertEqual(out.dtype, torch.float32)
                self.assertFalse(torch.isnan(out).any())

        with self.assertRaises(ValueError):
            build_train_transform(self.cfg, aug_preset="invalid")

        small = Image.new("RGB", (100, 100), color=(42, 84, 126))
        self.assertEqual(np.asarray(degrade_hires(small, degrade_all=False)).tolist(), np.asarray(small).tolist())
        noop = degrade_hires(
            small,
            degrade_all=True,
            downscale_prob=0.0,
            jpeg_prob=0.0,
            blur_prob=0.0,
            grayscale_prob=0.0,
            noise_prob=0.0,
        )
        self.assertEqual(np.asarray(noop).tolist(), np.asarray(small).tolist())

        noisy = degrade_hires(
            small,
            degrade_all=True,
            downscale_prob=0.0,
            jpeg_prob=0.0,
            blur_prob=0.0,
            grayscale_prob=0.0,
            noise_prob=1.0,
            noise_std_range=(5.0, 5.0),
        )
        self.assertEqual(noisy.size, (100, 100))
        self.assertEqual(noisy.mode, "RGB")
        self.assertNotEqual(np.asarray(noisy).tolist(), np.asarray(small).tolist())

    def test_crop_with_margin_clamps(self) -> None:
        img = Image.new("RGB", (100, 100))
        cropped = crop_with_margin(img, (0, 0, 50, 50), margin=0.2)
        self.assertEqual(cropped.size, (60, 60))

    def test_update_tracks_iou_and_expiry(self) -> None:
        tracks = update_tracks([], [(10, 10, 100, 100)], np.array([[0.8, 0.2]]))
        self.assertEqual(len(tracks), 1)
        tracks = update_tracks(tracks, [(12, 12, 100, 100)], np.array([[0.2, 0.8]]), alpha=0.5)
        self.assertTrue(np.allclose(tracks[0].ema_probs, [0.5, 0.5]))

        for _ in range(11):
            tracks = update_tracks(tracks, [], np.empty((0, 2)), max_missed=10)
        self.assertEqual(len(tracks), 0)

    def test_head_roundtrip_and_legacy_ckpt(self) -> None:
        torch.manual_seed(0)
        head = build_head("mlp", in_dim=16, hidden_dim=8, num_classes=7, dropout=0.25)
        head.eval()
        x = torch.randn(3, 16)
        with torch.inference_mode():
            expected = head(x)

        with tempfile.TemporaryDirectory() as tmp:
            p_new = Path(tmp) / "new.pt"
            torch.save({
                "arch": "mlp",
                "in_dim": 16,
                "hidden_dim": 8,
                "num_classes": 7,
                "dropout": 0.25,
                "state_dict": head.state_dict(),
            }, p_new)
            loaded, _ = load_head(p_new, torch.device("cpu"))
            with torch.inference_mode():
                self.assertTrue(torch.allclose(expected, loaded(x), atol=1e-6))

            # Legacy checkpoint without 'dropout' key
            p_old = Path(tmp) / "old.pt"
            torch.save({
                "arch": "mlp",
                "in_dim": 16,
                "hidden_dim": 8,
                "num_classes": 7,
                "state_dict": head.state_dict(),
            }, p_old)
            loaded_old, _ = load_head(p_old, torch.device("cpu"))
            with torch.inference_mode():
                self.assertTrue(torch.allclose(expected, loaded_old(x), atol=1e-6))

    def test_inference_path_parity(self) -> None:
        import importlib.util
        import app.live_fer as live_mod
        import scripts.eval_webcam as eval_mod

        spec = importlib.util.spec_from_file_location("predict_img_mod", PROJECT_ROOT / "scripts/05_predict_image.py")
        pred_mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(pred_mod)

        self.assertIs(live_mod.crop_to_tensor, crop_to_tensor)
        self.assertIs(eval_mod.crop_to_tensor, crop_to_tensor)
        self.assertIs(pred_mod.crop_to_tensor, crop_to_tensor)
        self.assertIs(live_mod.detect_faces_with_eyes, detect_faces_with_eyes)
        self.assertIs(eval_mod.detect_faces_with_eyes, detect_faces_with_eyes)
        self.assertIs(pred_mod.detect_faces_with_eyes, detect_faces_with_eyes)

        torch.manual_seed(0)
        backbone = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 224 * 224, 16))
        backbone.eval()
        head = build_head("mlp", in_dim=16, hidden_dim=8, num_classes=7, dropout=0.3)
        head.eval()

        post_tf = build_raw_post_transform(self.cfg)
        margin = float(self.cfg["crop_margin"])
        crop_fraction = float(self.cfg["harmonize_crop_fraction"])
        logit_bias = get_logit_bias_vector(self.cfg, self.cfg["class_names"])

        img = Image.new("RGB", (300, 300), color=(90, 140, 180))
        box = (50, 50, 150, 150)

        crop_shared = crop_to_tensor(img, box, post_tf, crop_margin=margin, crop_fraction=crop_fraction).unsqueeze(0)
        crop_manual = post_tf(harmonize(crop_with_margin(img, box, margin=margin), crop_fraction=1.0)).unsqueeze(0)
        self.assertTrue(torch.allclose(crop_shared, crop_manual, atol=1e-6))

        eyes = (np.array([95.0, 105.0], dtype=np.float32), np.array([155.0, 115.0], dtype=np.float32))
        crop_aligned = crop_to_tensor(img, box, post_tf, crop_margin=margin, crop_fraction=crop_fraction, eyes=eyes).unsqueeze(0)
        crop_aligned_ref = post_tf(align_face_eyes(img, eyes[0], eyes[1])).unsqueeze(0)
        self.assertEqual(tuple(crop_aligned.shape), (1, 3, 224, 224))
        self.assertTrue(torch.allclose(crop_aligned, crop_aligned_ref, atol=1e-6))

        p_shared = predict_probs_batch(backbone, head, crop_aligned, l2_norm=True, logit_bias=logit_bias)
        p_manual = predict_probs_batch(backbone, head, crop_aligned_ref, l2_norm=True, logit_bias=logit_bias)
        self.assertTrue(np.allclose(p_shared, p_manual, atol=1e-6))

        # Per-class logit_bias shifts target probability upward
        boosted = logit_bias.copy()
        boosted[5] += 10.0  # sadness
        p_boosted = predict_probs_batch(backbone, head, crop_aligned, l2_norm=True, logit_bias=boosted)
        self.assertGreater(p_boosted[0, 5], p_shared[0, 5])

    def test_resolve_device(self) -> None:
        self.assertEqual(resolve_device("cpu").type, "cpu")
        self.assertIn(resolve_device("auto").type, {"cuda", "mps", "cpu"})

    def test_emotion_serial_sender_dedups_and_closes(self) -> None:
        sender = EmotionSerialSender(None)
        sender.send(3)  # no-op without port

        class _MockSer:
            def __init__(self) -> None:
                self.writes: list[bytes] = []
                self.closed = False

            def write(self, data: bytes) -> None:
                self.writes.append(data)

            def close(self) -> None:
                self.closed = True

        mock = _MockSer()
        sender._ser = mock
        sender.send(3)
        sender.send(3)  # duplicate suppressed
        sender.send(0)
        sender.close()
        self.assertEqual(mock.writes, [b"3", b"0", b"7"])
        self.assertTrue(mock.closed)


if __name__ == "__main__":
    unittest.main()
