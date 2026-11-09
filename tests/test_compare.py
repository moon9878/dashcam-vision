import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashcam_cv.compare import (  # noqa: E402
    CompareVideoWriter,
    ComparisonSummary,
    DetectionSettings,
    compare_frame,
    list_local_samples,
    preprocessors,
    resolve_local_sample,
    save_report,
    unique_path,
)
from dashcam_cv.video import Timeline, iter_timed_frames, scan_timeline  # noqa: E402


class FakeDetector:
    """Stands in for PretrainedDetector so the pipeline logic is tested without model weights."""

    model_name = "fake.pt"
    device = torch.device("cpu")  # same type as PretrainedDetector.device
    model = SimpleNamespace(names={0: "car"})

    def __init__(self, mutate=False):
        self.seen = []
        self.mutate = mutate
        self.calls = []

    def predict(self, source, confidence=0.25, imgsz=640):
        self.calls.append((confidence, imgsz))
        self.seen.append(source.copy())
        if self.mutate:
            source[0, 0, 0] = 255  # must fail: shared input is read-only on the original path
        return [SimpleNamespace(boxes=None, speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5},
                                plot=lambda: np.zeros((8, 8, 3), np.uint8))]


def make_video(path, frames=12, size=(64, 48), fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), i * 10, np.uint8)
        writer.write(frame)
    writer.release()


class CompareFrameTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
        self.settings = DetectionSettings("fake.pt", "cpu", 640, 0.3)

    def test_all_paths_receive_identical_input_and_settings(self):
        det = FakeDetector()
        fc = compare_frame(self.frame, det, self.settings, preprocessors(), index=3, timestamp_ms=1234.0)
        self.assertEqual(list(fc.paths), ["original", "balanced", "night"])
        # original path got the raw frame; every path used the same confidence and imgsz
        np.testing.assert_array_equal(det.seen[0], self.frame)
        self.assertEqual(set(det.calls), {(0.3, 640)})
        self.assertEqual(len(det.calls), 3)
        self.assertFalse(np.array_equal(det.seen[1], self.frame))  # enhanced differs
        self.assertEqual(det.seen[1].shape, self.frame.shape)
        self.assertEqual(fc.timestamp_ms, 1234.0)

    def test_execution_order_rotates_but_result_order_is_canonical(self):
        det0, det1 = FakeDetector(), FakeDetector()
        fc0 = compare_frame(self.frame, det0, self.settings, preprocessors(), index=0)
        fc1 = compare_frame(self.frame, det1, self.settings, preprocessors(), index=1)
        self.assertEqual(list(fc0.paths), list(fc1.paths))  # display order unchanged
        np.testing.assert_array_equal(det0.seen[0], self.frame)  # index 0: original runs first
        self.assertFalse(np.array_equal(det1.seen[0], self.frame))  # index 1: an enhanced path runs first
        self.assertEqual(fc0.input_hash, fc1.input_hash)

    def test_input_frame_is_not_modified(self):
        before = self.frame.copy()
        compare_frame(self.frame, FakeDetector(), self.settings, preprocessors())
        np.testing.assert_array_equal(self.frame, before)

    def test_path_that_mutates_shared_input_fails(self):
        with self.assertRaises(ValueError):
            compare_frame(self.frame, FakeDetector(mutate=True), self.settings, preprocessors())

    def test_settings_must_match_detector(self):
        with self.assertRaises(ValueError):
            compare_frame(self.frame, FakeDetector(), DetectionSettings("other.pt", "cpu"), preprocessors())

    def test_summary_separates_first_frame_from_steady_state(self):
        det = FakeDetector()
        summary = ComparisonSummary(preprocessors())
        for i in range(3):
            summary.add(compare_frame(self.frame, det, self.settings, preprocessors(), index=i, timestamp_ms=i * 100.0))
        stats = summary.per_path()["balanced"]["preprocess"]
        self.assertEqual(summary.frames, 3)
        self.assertIsNotNone(stats["first_ms"])
        self.assertIsNotNone(stats["steady_mean_ms"])


class FastPathTests(unittest.TestCase):
    def test_all_five_paths_available_and_default_unchanged(self):
        from dashcam_cv.compare import ALL_PATHS, PATH_LABELS, PATH_ORDER
        self.assertEqual(PATH_ORDER, ("original", "balanced", "night"))
        cfgs = preprocessors(ALL_PATHS)
        self.assertEqual(list(cfgs), list(ALL_PATHS))
        self.assertIsNone(cfgs["original"])
        self.assertEqual(cfgs["fast_balanced"].denoise_method, "bilateral")
        self.assertEqual(cfgs["balanced"].denoise_method, "nlm")
        self.assertTrue(all(p in PATH_LABELS for p in ALL_PATHS))
        with self.assertRaises(ValueError):
            preprocessors(("original", "no_such_preset"))

    def test_fast_paths_share_the_same_input_and_settings(self):
        from dashcam_cv.compare import ALL_PATHS
        frame = np.random.default_rng(1).integers(0, 255, (96, 128, 3), dtype=np.uint8)
        det = FakeDetector()
        fc = compare_frame(frame, det, DetectionSettings("fake.pt", "cpu", 640, 0.3), preprocessors(ALL_PATHS))
        self.assertEqual(len(fc.paths), 5)
        self.assertEqual(set(det.calls), {(0.3, 640)})
        np.testing.assert_array_equal(det.seen[0], frame)

    def test_composite_width_stays_bounded_with_five_panels(self):
        from dashcam_cv.compare import ALL_PATHS, compose_panels
        fc = compare_frame(np.zeros((360, 640, 3), np.uint8), FakeDetector(), DetectionSettings("fake.pt", "cpu"), preprocessors(ALL_PATHS))
        canvas = compose_panels(fc)
        self.assertLessEqual(canvas.shape[1], 1920)
        self.assertEqual(canvas.shape[0] % 2, 0)
        self.assertEqual(canvas.shape[1] % 2, 0)


class LocalSampleTests(unittest.TestCase):
    def test_selection_is_confined_to_base_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "web_samples"
            (base / "sub").mkdir(parents=True)
            (base / "ok.mkv").write_bytes(b"x")
            (base / "notes.txt").write_text("x")
            (base / "sub" / "nested.mkv").write_bytes(b"x")
            (Path(tmp) / "outside.mkv").write_bytes(b"x")
            self.assertEqual([p.name for p in list_local_samples(base)], ["ok.mkv"])
            self.assertEqual(resolve_local_sample(base, "ok.mkv").name, "ok.mkv")
            for bad in ("../outside.mkv", "sub/nested.mkv", "notes.txt", "missing.mkv", "..\\outside.mkv", str(Path(tmp) / "outside.mkv")):
                with self.assertRaises(ValueError, msg=bad):
                    resolve_local_sample(base, bad)


class TimelineTests(unittest.TestCase):
    def test_vfr_duration_uses_timestamps_not_frame_count_over_fps(self):
        stamps = np.array([0, 67, 134, 201, 1534, 1601, 1668], dtype=float)
        tl = Timeline(stamps, nominal_fps=30.0, container_frame_count=449)
        self.assertTrue(tl.is_vfr)
        self.assertEqual(tl.frame_count, 7)
        self.assertNotAlmostEqual(tl.duration_s, tl.container_frame_count / 30.0, places=1)
        self.assertAlmostEqual(tl.duration_s, (1668 + 67) / 1000.0, places=2)

    def test_constant_rate_is_not_vfr(self):
        tl = Timeline(np.arange(0, 1000, 41.7), nominal_fps=24.0, container_frame_count=24)
        self.assertFalse(tl.is_vfr)

    def test_iter_timed_frames_indices_stride_and_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.avi"
            make_video(path, frames=12)
            tl = scan_timeline(path)
            self.assertEqual(tl.frame_count, 12)
            got = [(i, round(ts)) for i, ts, _ in iter_timed_frames(path, tl, start=2, stride=3)]
            self.assertEqual([i for i, _ in got], [2, 5, 8, 11])
            self.assertEqual(got[0][1], round(tl.timestamps_ms[2]))
            frames = list(iter_timed_frames(path, tl, start=4, max_frames=2))
            self.assertEqual([i for i, _, _ in frames], [4, 5])
            self.assertAlmostEqual(float(frames[0][2].mean()), 40, delta=6)  # content of frame 4 (value 40)
            with self.assertRaises(ValueError):
                list(iter_timed_frames(path, tl, start=99))


class OutputSafetyTests(unittest.TestCase):
    def test_unique_path_never_reuses_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            first = unique_path(d, "r", ".json")
            first.write_text("a")
            second = unique_path(d, "r", ".json")
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_text(), "a")

    def test_writer_removes_partial_file_on_failure_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "o.mp4"
            fc = compare_frame(np.zeros((48, 64, 3), np.uint8), FakeDetector(), DetectionSettings("fake.pt", "cpu"), preprocessors())
            with self.assertRaises(RuntimeError):
                with CompareVideoWriter(out, 10.0) as w:
                    w.write(fc)
                    raise RuntimeError("boom")
            self.assertFalse(out.exists())
            out.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                CompareVideoWriter(out, 10.0)
            self.assertEqual(out.read_bytes(), b"keep")

    def test_report_files_are_new_and_state_that_counts_are_not_unique_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = ComparisonSummary(preprocessors())
            settings = DetectionSettings("fake.pt", "cpu")
            summary.add(compare_frame(np.zeros((48, 64, 3), np.uint8), FakeDetector(), settings, preprocessors()))
            kwargs = dict(settings=settings, video_meta={}, run_meta={}, detector_info={}, summary=summary)
            j1, c1 = save_report(Path(tmp), "rep", **kwargs)
            j2, c2 = save_report(Path(tmp), "rep", **kwargs)
            self.assertEqual(len({j1, c1, j2, c2}), 4)
            text = j1.read_text(encoding="utf-8")
            self.assertIn("고유 객체 수가 아닙니다", text)
            self.assertNotIn("정확도 향상", text)


if __name__ == "__main__":
    unittest.main()
