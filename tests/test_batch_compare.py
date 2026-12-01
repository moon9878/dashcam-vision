import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from scripts.batch_compare import run_batch, sample_indices
from dashcam_cv.compare_ui import reset_changed_context
from dashcam_cv.enhancement import EnhancementConfig, enhance_frame


class FakeDetector:
    model_name = "fake.pt"
    device = torch.device("cpu")
    model = SimpleNamespace(names={0: "car"})

    def predict(self, source, confidence, imgsz):
        return [SimpleNamespace(boxes=None, speed={}, plot=lambda: source.copy())]

    def describe(self):
        return {"model": self.model_name, "device": "cpu"}


class BatchTests(unittest.TestCase):
    def test_sampling_no_duplicates_and_endpoints(self):
        self.assertEqual(sample_indices(4, 10), [0, 1, 2, 3])
        self.assertEqual(sample_indices(101, 3), [0, 50, 100])

    def test_fast_path_preserves_input_and_bypasses_nlm(self):
        from unittest.mock import patch
        frame = np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        before = frame.copy()
        with patch('cv2.fastNlMeansDenoisingColored', side_effect=AssertionError('NLM used')):
            result = enhance_frame(frame, EnhancementConfig(denoise_method='bilateral'))
        self.assertEqual(result.shape, frame.shape)
        np.testing.assert_array_equal(before, frame)
        with self.assertRaises(ValueError):
            EnhancementConfig(denoise_method='unknown')

    def test_existing_default_preserves_legacy_pixels(self):
        frame = np.random.default_rng(5).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        denoised = cv2.fastNlMeansDenoisingColored(frame, None, 3, 3, 7, 21)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(2, (8, 8)).apply(l)
        legacy = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        np.testing.assert_array_equal(enhance_frame(frame), legacy)

    def test_stale_results_reset_only_on_context_change(self):
        state = {'context': ('a', .25), 'result': 'old', 'unrelated': 1}
        reset_changed_context(state, 'context', ('a', .25), ('result',))
        self.assertEqual(state['result'], 'old')
        reset_changed_context(state, 'context', ('b', .25), ('result',))
        self.assertNotIn('result', state)
        self.assertEqual(state['unrelated'], 1)

    def test_batch_reports_same_sample_ids_and_configs_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'clip.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
            self.assertTrue(writer.isOpened())
            for i in range(6):
                writer.write(np.full((48, 64, 3), i*20, np.uint8))
            writer.release()
            args = argparse.Namespace(frames=3, confidence=.25, imgsz=320,
                paths=['original', 'fast_balanced'], videos=[str(source)],
                samples_dir=root, output=root/'out', model='fake.pt', save_previews=True)
            out = run_batch(args, FakeDetector())
            report = json.loads(next(out.glob('*/comparison.json')).read_text(encoding='utf-8'))
            self.assertEqual([r['frame_index'] for r in report['frames']], [0, 2, 5])
            for record in report['frames']:
                self.assertEqual(list(record['paths']), args.paths)
            self.assertEqual(report['run']['enhancement_configs']['fast_balanced']['denoise_method'], 'bilateral')
            self.assertTrue(report['video']['sha256'])
            self.assertEqual(len(list(out.glob('*/*.png'))), 3)
            original = next(out.glob('*/comparison.json')).read_bytes()
            second = run_batch(args, FakeDetector())
            self.assertNotEqual(out, second)
            self.assertEqual(next(out.glob('*/comparison.json')).read_bytes(), original)
