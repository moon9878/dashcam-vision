import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from dashcam_cv.enhancement import EnhancementConfig, PRESETS, enhance_frame
from scripts.enhance_video import process_video


class EnhancementTests(unittest.TestCase):
    def test_presets_preserve_input(self):
        frame = np.random.default_rng(42).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        original = frame.copy()
        for cfg in PRESETS.values():
            out = enhance_frame(frame, cfg)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            np.testing.assert_array_equal(frame, original)
        np.testing.assert_array_equal(enhance_frame(frame, PRESETS["off"]), frame)

    def test_gamma_and_validation(self):
        frame = np.full((32, 32, 3), 40, dtype=np.uint8)
        self.assertGreater(enhance_frame(frame, EnhancementConfig(0, 0, 1.5)).mean(), 40)
        for invalid in (None, np.zeros((4, 4)), np.zeros((4, 4, 3), dtype=float)):
            with self.assertRaises(ValueError):
                enhance_frame(invalid)
        with self.assertRaises(ValueError):
            EnhancementConfig(gamma=0)

    def test_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp)/"input.avi", Path(tmp)/"output.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
            self.assertTrue(writer.isOpened())
            for value in (20, 40, 60, 80):
                writer.write(np.full((48, 64, 3), value, np.uint8))
            writer.release()
            self.assertEqual(process_video(source, out, "light", True, 3), 3)
            cap = cv2.VideoCapture(str(out))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 12, places=1)
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (48, 128))
            with self.assertRaises(ValueError):
                process_video(source, out)
