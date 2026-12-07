import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
import yaml

from app.live_fer import update_tracks
from src.data.preprocess import build_transform, crop_with_margin, harmonize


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


if __name__ == "__main__":
    unittest.main()
