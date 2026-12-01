import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from dashcam_cv import annotation_store as store
from dashcam_cv import eval_runner
from dashcam_cv.evaluation import clip_box, iou, match_frame, score_frame, validate_boxes
from dashcam_cv.provenance import file_sha256
from test_compare import FakeDetector


class FakeBoxes:
    """Same surface as ultralytics Boxes for what compare._collect uses (supports len())."""

    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = cls, conf, xyxy

    def __len__(self):
        return len(self.cls)


class ScriptedDetector(FakeDetector):
    """Returns the same fixed detections for every call (class ids index ``names``)."""
    model = SimpleNamespace(names={0: "car", 1: "person"})

    def __init__(self, detections):
        super().__init__()
        self.detections = detections  # [(class_id, conf, [x1,y1,x2,y2])]

    def predict(self, source, confidence=0.25, imgsz=640):
        self.calls.append((confidence, imgsz))
        if self.detections:
            boxes = FakeBoxes(torch.tensor([d[0] for d in self.detections]), torch.tensor([d[1] for d in self.detections]),
                              torch.tensor([d[2] for d in self.detections], dtype=torch.float32))
        else:
            boxes = None
        return [SimpleNamespace(boxes=boxes, speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5},
                                plot=lambda: np.zeros((8, 8, 3), np.uint8))]


def make_dataset(root: Path, frames):
    """frames: list of dicts with id, state in {human, ai, unconfirmed}, boxes."""
    (root / "images").mkdir(parents=True)
    items = []
    for n, f in enumerate(frames):
        path = root / "images" / f"{f['id']}.png"
        img = np.full((48, 64, 3), 20 + n * 10, np.uint8)
        path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
        item = {"id": f["id"], "image": f"images/{f['id']}.png", "image_sha256": file_sha256(path), "width": 64, "height": 48,
                "frame_index": n, "timestamp_ms": n * 100.0, "boxes": f.get("boxes", []), "reviewed": f["state"] != "unconfirmed"}
        if f["state"] == "ai":
            item.update(annotation_method="ai_visual_review", human_verified=False, review_status="ai_reviewed_reference")
        elif f["state"] == "human":
            item.update(annotation_method="manual_review", human_verified=True, review_status="human_confirmed")
        else:
            item.update(review_status="needs_human_review")
        items.append(item)
    (root / "annotations.json").write_text(json.dumps({"schema_version": 1, "images": items}), encoding="utf-8")
    return root


CAR = {"class": "car", "xyxy": [1, 1, 30, 30]}
FRAMES = [
    {"id": "vidA_000000", "state": "human", "boxes": [CAR]},
    {"id": "vidA_000001", "state": "ai", "boxes": [CAR]},
    {"id": "vidB_000002", "state": "unconfirmed", "boxes": [CAR]},
]


def run(root, mode, detections=((0, .9, [1, 1, 30, 30]),), **kw):
    with patch("dashcam_cv.eval_runner.PretrainedDetector", return_value=ScriptedDetector(list(detections))):
        return eval_runner.run_evaluation(root, mode, kw.pop("paths", ["original", "balanced"]), model="fake.pt", **kw)


class MatchingTests(unittest.TestCase):
    def test_one_to_one_duplicate_and_miss(self):
        gt = [{"class": "car", "xyxy": [0, 0, 10, 10]}, {"class": "car", "xyxy": [20, 20, 30, 30]}]
        pred = [{"class": "car", "xyxy": [0, 0, 10, 10], "confidence": .9}, {"class": "car", "xyxy": [0, 0, 10, 10], "confidence": .8}]
        m = match_frame(gt, pred)["car"]
        self.assertEqual((len(m["tp"]), m["fp"], m["fn"]), (1, [1], [1]))  # duplicate -> FP, second car missed -> FN

    def test_higher_confidence_prediction_takes_the_truth_box(self):
        gt = [{"class": "car", "xyxy": [0, 0, 10, 10]}]
        pred = [{"class": "car", "xyxy": [0, 0, 10, 10], "confidence": .3}, {"class": "car", "xyxy": [1, 1, 10, 10], "confidence": .9}]
        m = match_frame(gt, pred)["car"]
        self.assertEqual(m["tp"][0][0], 1)  # the .9 prediction (index 1) matched
        self.assertEqual(m["fp"], [0])

    def test_class_must_match_and_empty_classes_are_zero(self):
        s = score_frame([{"class": "car", "xyxy": [0, 0, 10, 10]}], [{"class": "truck", "xyxy": [0, 0, 10, 10], "confidence": .9}])
        self.assertEqual(s["car"], {"tp": 0, "fp": 0, "fn": 1})
        self.assertEqual(s["truck"], {"tp": 0, "fp": 1, "fn": 0})
        self.assertEqual(s["person"], {"tp": 0, "fp": 0, "fn": 0})

    def test_iou_threshold_is_inclusive(self):
        gt = [{"class": "car", "xyxy": [0, 0, 10, 10]}]
        exact = [{"class": "car", "xyxy": [0, 0, 5, 10], "confidence": .9}]  # IoU exactly .5
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 5, 10]), .5)
        self.assertEqual(score_frame(gt, exact, .5)["car"]["tp"], 1)
        self.assertEqual(score_frame(gt, [{"class": "car", "xyxy": [0, 0, 4.9, 10], "confidence": .9}], .5)["car"]["tp"], 0)
        with self.assertRaises(ValueError):
            score_frame(gt, exact, 0)

    def test_truncated_prediction_is_clipped_to_the_image(self):
        gt = [{"class": "car", "xyxy": [40, 20, 64, 48]}]  # touches the image border
        pred = [{"class": "car", "xyxy": [40, 20, 90, 70], "confidence": .9}]  # extends beyond 64x48
        self.assertEqual(score_frame(gt, pred, .5)["car"]["tp"], 0)  # unclipped IoU is too low
        self.assertEqual(score_frame(gt, pred, .5, size=(64, 48))["car"]["tp"], 1)
        self.assertEqual(clip_box([-5, -5, 100, 100], 64, 48), [0, 0, 64, 48])

    def test_invalid_ground_truth_boxes_are_rejected(self):
        bad = [
            {"class": "car", "xyxy": [10, 0, 0, 10]}, {"class": "car", "xyxy": [5, 5, 5, 9]}, {"class": "car", "xyxy": [0, 0, float("nan"), 10]},
            {"class": "car", "xyxy": [0, 0, float("inf"), 10]}, {"class": "car", "xyxy": [-1, 0, 10, 10]}, {"class": "car", "xyxy": [0, 0, 65, 10]},
            {"class": "car", "xyxy": [0, 0, "10", 10]}, {"class": "car", "xyxy": [True, 0, 10, 10]}, {"class": "car", "xyxy": [0, 0, 10]},
            {"class": "dog", "xyxy": [0, 0, 10, 10]},
        ]
        for box in bad:
            with self.assertRaises(ValueError, msg=str(box)):
                validate_boxes([box], 64, 48)
        validate_boxes([{"class": "car", "xyxy": [0, 0, 64, 48]}], 64, 48)  # full-image box touching all borders is valid


class SelectionTests(unittest.TestCase):
    def test_states_are_never_mixed_up(self):
        for state, expected in (("human", store.HUMAN), ("ai", store.AI_REFERENCE), ("unconfirmed", store.UNCONFIRMED)):
            with tempfile.TemporaryDirectory() as tmp:
                data = json.loads((make_dataset(Path(tmp) / "d", [{"id": "x_000000", "state": state}]) / "annotations.json").read_text())
                self.assertEqual(store.label_state(data["images"][0]), expected)
        legacy = {"reviewed": True}  # records saved before provenance fields existed
        self.assertEqual(store.label_state(legacy), store.HUMAN)
        self.assertEqual(store.label_state({"reviewed": True, "annotation_method": "ai_visual_review"}), store.AI_REFERENCE)
        self.assertEqual(store.label_state({"reviewed": False, "annotation_method": "ai_visual_review"}), store.UNCONFIRMED)

    def test_full_mode_refuses_unconfirmed_and_unapproved_ai(self):
        imgs = json.loads(json.dumps([{"id": "a", "reviewed": True}, {"id": "b", "reviewed": False}]))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            eval_runner.select_frames(imgs, eval_runner.FULL)
        ai = [{"id": "a", "reviewed": True, "annotation_method": "ai_visual_review"}]
        with self.assertRaisesRegex(ValueError, "AI reference"):
            eval_runner.select_frames(ai, eval_runner.FULL)
        self.assertEqual(len(eval_runner.select_frames(ai, eval_runner.FULL, allow_ai_reference=True)[0]), 1)

    def test_preliminary_human_only_lists_everything_it_excluded(self):
        imgs = [{"id": "h", "reviewed": True}, {"id": "a", "reviewed": True, "annotation_method": "ai_visual_review"}, {"id": "u", "reviewed": False}]
        selected, excluded = eval_runner.select_frames(imgs, eval_runner.PRELIM_HUMAN)
        self.assertEqual([i["id"] for i in selected], ["h"])
        self.assertEqual({e["id"]: e["reason"] for e in excluded}, {"a": "ai_reference_not_allowed_in_human_only", "u": "unconfirmed"})
        with self.assertRaises(ValueError):  # nothing human-confirmed: no silent empty "evaluation"
            eval_runner.select_frames([imgs[1], imgs[2]], eval_runner.PRELIM_HUMAN)

    def test_unconfirmed_is_excluded_even_when_ai_is_explicitly_allowed(self):
        imgs = [{"id": "h", "reviewed": True}, {"id": "a", "reviewed": True, "annotation_method": "ai_visual_review"}, {"id": "u", "reviewed": False}]
        selected, excluded = eval_runner.select_frames(imgs, eval_runner.PRELIM_AI)
        self.assertEqual([i["id"] for i in selected], ["h", "a"])
        self.assertEqual([e["id"] for e in excluded], ["u"])


class RunRecordingTests(unittest.TestCase):
    def test_preliminary_human_report_records_scope_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES)
            out = run(root, eval_runner.PRELIM_HUMAN)
            self.assertTrue(out.name.startswith("evaluation_prelim_human_"))
            rep = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual((rep["status"], rep["is_preliminary"], rep["mode"]), ("completed", True, "prelim_human"))
            self.assertIn("예비", rep["title"])
            self.assertIn("3장 중 1장", rep["scope_warning"])
            sel = rep["selection"]
            self.assertEqual(sel["frame_ids_used"], ["vidA_000000"])
            self.assertEqual({e["id"] for e in sel["excluded"]}, {"vidA_000001", "vidB_000002"})
            self.assertEqual(sel["by_label_source"], {"human": 1, "ai_reference": 0})
            self.assertEqual(sel["label_source_ratio"]["human"], 1.0)
            self.assertFalse(rep["ai_reference_included"])
            gt = rep["ground_truth"]
            self.assertTrue(gt["subset_sha256"] and gt["annotations_sha256"])
            self.assertEqual(gt["class_gt_counts"]["car"], 1)
            prov = rep["provenance"]
            for key in ("git", "packages", "model", "device", "detection_settings", "enhancement_configs", "timing_method"):
                self.assertIn(key, prov)
            self.assertIn("available", prov["git"])
            self.assertIn("torch", prov["packages"])
            self.assertIsNone(prov["model"]["weights_sha256"])  # fake detector has no weights file: recorded as unknown, not invented
            self.assertTrue(prov["model"]["reason"])
            self.assertEqual(rep["settings"]["imgsz"], 640)
            self.assertTrue((out / "metrics.csv").is_file() and (out / "cases.csv").is_file())

    def test_ai_included_run_is_separate_and_labelled_not_human_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES)
            out = run(root, eval_runner.PRELIM_AI)
            self.assertTrue(out.name.startswith("evaluation_prelim_ai_included_"))
            rep = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["ai_reference_included"])
            self.assertIn("AI", rep["title"])
            self.assertIn("사람이 검증한 정답", rep["reference_warning"])
            self.assertEqual(rep["selection"]["by_label_source"], {"human": 1, "ai_reference": 1})
            self.assertEqual(rep["selection"]["label_source_ratio"]["ai_reference"], 0.5)
            self.assertEqual(rep["selection"]["excluded"], [{"id": "vidB_000002", "reason": "unconfirmed"}])

    def test_full_mode_with_unconfirmed_fails_before_loading_a_model_or_writing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES)
            with patch("dashcam_cv.eval_runner.PretrainedDetector") as loader:
                with self.assertRaisesRegex(ValueError, "reviewed"):
                    eval_runner.run_evaluation(root, eval_runner.FULL, ["original"], model="fake.pt")
                loader.assert_not_called()
            self.assertEqual(list(root.glob("evaluation*")), [])

    def test_classes_without_ground_truth_are_marked_not_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES[:1])
            out = run(root, eval_runner.PRELIM_HUMAN, detections=((0, .9, [1, 1, 30, 30]), (1, .8, [40, 5, 50, 20])))  # also predicts a person
            rep = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
            rows = {(r["path"], r["class"]): r for r in rep["metrics"]}
            person = rows[("original", "person")]
            self.assertEqual((person["status"], person["gt_count"], person["fp"]), ("no_ground_truth", 0, 1))
            self.assertIsNone(person["precision"])
            self.assertIsNone(person["recall"])
            self.assertEqual(rows[("original", "car")]["status"], "evaluated")
            self.assertIn("person", rep["ground_truth"]["classes_without_ground_truth"])

    def test_image_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES[:1])
            (root / "images" / "vidA_000000.png").write_bytes(cv2.imencode(".png", np.full((48, 64, 3), 99, np.uint8))[1].tobytes())
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                run(root, eval_runner.PRELIM_HUMAN)

    def test_failure_midway_is_recorded_as_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", [{"id": "v_000000", "state": "human", "boxes": [CAR]}, {"id": "v_000001", "state": "human", "boxes": [CAR]}])
            real = eval_runner.compare_frame
            calls = {"n": 0}

            def flaky(*a, **k):
                calls["n"] += 1
                if calls["n"] == 3:  # warm-up(1), frame 1(2), frame 2(3) -> fails on the second frame
                    raise RuntimeError("boom")
                return real(*a, **k)

            with patch("dashcam_cv.eval_runner.compare_frame", side_effect=flaky):
                with self.assertRaises(eval_runner.EvaluationError) as cm:
                    run(root, eval_runner.PRELIM_HUMAN)
            rep = json.loads((cm.exception.out_dir / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual((rep["status"], rep["frames_completed"], rep["frames_planned"]), ("partial", 1, 2))
            self.assertIn("boom", rep["error"])
            self.assertTrue(eval_runner.staleness(rep, root))  # a partial result is never presented as current

    def test_results_become_stale_when_labels_images_or_presets_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES[:1])
            rep = json.loads((run(root, eval_runner.PRELIM_HUMAN) / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_runner.staleness(rep, root), [])
            self.assertTrue(eval_runner.staleness(rep, root, current_settings={**rep["settings"], "confidence": 0.9}))
            ann = json.loads((root / "annotations.json").read_text())
            ann["images"][0]["boxes"][0]["xyxy"] = [2, 2, 30, 30]
            (root / "annotations.json").write_text(json.dumps(ann))
            self.assertTrue(any("정답" in r for r in eval_runner.staleness(rep, root)))
            ann["images"][0]["boxes"][0]["xyxy"] = [1, 1, 30, 30]
            (root / "annotations.json").write_text(json.dumps(ann))
            self.assertEqual(eval_runner.staleness(rep, root), [])
            (root / "images" / "vidA_000000.png").write_bytes(cv2.imencode(".png", np.full((48, 64, 3), 7, np.uint8))[1].tobytes())
            self.assertTrue(any("이미지" in r for r in eval_runner.staleness(rep, root)))

    def test_label_protocol_is_recorded_and_legacy_frames_are_flagged_in_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES[:1])  # human frame saved before the all-visible rule existed
            rep = json.loads((run(root, eval_runner.PRELIM_HUMAN) / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["selection"]["label_protocol"], {"legacy": 1})
            self.assertIn("재확인", rep["protocol_warning"])
            self.assertEqual(rep["label_protocol"]["current_rule"], store.LABEL_PROTOCOL)
            item = store.load(root)["images"][0]
            store.save_frame(root, item["id"], item["boxes"], expected_revision=store.record_revision(item), allow_human_overwrite=True)
            saved = store.load(root)["images"][0]
            self.assertEqual((saved["label_protocol"], store.protocol_status(saved)), (store.LABEL_PROTOCOL, "current"))
            rep2 = json.loads((run(root, eval_runner.PRELIM_HUMAN) / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(rep2["selection"]["label_protocol"], {"current": 1})
            self.assertIsNone(rep2["protocol_warning"])
        self.assertEqual(store.protocol_status({"reviewed": False}), "n/a")

    def test_each_run_gets_a_new_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", FRAMES[:1])
            self.assertNotEqual(run(root, eval_runner.PRELIM_HUMAN), run(root, eval_runner.PRELIM_HUMAN))


class AnnotationStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_dataset(Path(self._tmp.name) / "d", FRAMES)

    def tearDown(self):
        self._tmp.cleanup()

    def rec(self, ident):
        return next(i for i in store.load(self.root)["images"] if i["id"] == ident)

    def test_save_backs_up_first_and_only_touches_one_frame(self):
        before = store.load(self.root)
        r = self.rec("vidB_000002")
        store.save_frame(self.root, "vidB_000002", [CAR], expected_revision=store.record_revision(r))
        after = store.load(self.root)
        backups = list((self.root / "annotation_backups").glob("annotations_*.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(json.loads(backups[0].read_text())["images"], before["images"])  # backup = state before the save
        for a, b in zip(before["images"], after["images"]):
            if a["id"] != "vidB_000002":
                self.assertEqual(a, b)
        saved = self.rec("vidB_000002")
        self.assertEqual((store.label_state(saved), saved["human_verified"], saved["review_status"]), (store.HUMAN, True, "human_confirmed"))

    def test_stale_revision_is_rejected_and_file_unchanged(self):
        r = self.rec("vidB_000002")
        stale = store.record_revision(r)
        store.save_frame(self.root, "vidB_000002", [CAR], expected_revision=stale)  # another writer got there first
        snapshot = (self.root / "annotations.json").read_bytes()
        with self.assertRaises(store.SaveConflict):
            store.save_frame(self.root, "vidB_000002", [{"class": "car", "xyxy": [2, 2, 9, 9]}], expected_revision=stale, allow_human_overwrite=True)
        self.assertEqual((self.root / "annotations.json").read_bytes(), snapshot)

    def test_human_confirmed_frame_needs_explicit_overwrite_permission(self):
        r = self.rec("vidA_000000")
        with self.assertRaises(store.OverwriteNotAllowed):
            store.save_frame(self.root, "vidA_000000", [], expected_revision=store.record_revision(r))
        self.assertEqual(self.rec("vidA_000000")["boxes"], [CAR])
        store.save_frame(self.root, "vidA_000000", [], expected_revision=store.record_revision(r), allow_human_overwrite=True)
        self.assertEqual(self.rec("vidA_000000")["boxes"], [])
        self.assertEqual(len(list((self.root / "annotation_backups").glob("*.json"))), 1)  # the previous human label is recoverable

    def test_ai_reference_becomes_human_only_through_an_explicit_save(self):
        r = self.rec("vidA_000001")
        self.assertEqual(store.label_state(r), store.AI_REFERENCE)
        store.save_frame(self.root, "vidA_000001", r["boxes"], expected_revision=store.record_revision(r))
        saved = self.rec("vidA_000001")
        self.assertEqual((store.label_state(saved), saved["annotation_method"]), (store.HUMAN, "model_assisted_human_review"))

    def test_invalid_boxes_are_not_saved(self):
        r = self.rec("vidB_000002")
        before = (self.root / "annotations.json").read_bytes()
        with self.assertRaises(ValueError):
            store.save_frame(self.root, "vidB_000002", [{"class": "car", "xyxy": [0, 0, 999, 10]}], expected_revision=store.record_revision(r))
        self.assertEqual((self.root / "annotations.json").read_bytes(), before)
        self.assertFalse((self.root / "annotation_backups").exists())

    def test_drafts_are_kept_separately_and_never_count_as_reviewed(self):
        r = self.rec("vidB_000002")
        rev = store.record_revision(r)
        store.save_draft(self.root, "vidB_000002", [{"class": "person", "xyxy": [1, 1, 9, 9]}], rev, "record")
        draft = store.load_drafts(self.root)["vidB_000002"]
        self.assertEqual((draft["base_revision"], len(draft["boxes"])), (rev, 1))
        self.assertEqual(store.label_state(self.rec("vidB_000002")), store.UNCONFIRMED)
        self.assertEqual(self.rec("vidB_000002")["boxes"], [CAR])  # annotations.json untouched
        self.assertTrue(store.discard_draft(self.root, "vidB_000002"))
        self.assertEqual(store.load_drafts(self.root), {})

    def test_progress_and_navigation(self):
        images = store.load(self.root)["images"]
        self.assertEqual(store.counts(images), {"human": 1, "ai_reference": 1, "unconfirmed": 1, "total": 3})
        ids = store.filtered_ids(images, "모든 프레임")
        self.assertEqual(store.step(ids, ids[0], -1), None)
        self.assertEqual(store.step(ids, ids[0], +1), ids[1])
        self.assertEqual(store.next_unconfirmed(images, "vidA_000000"), "vidB_000002")
        self.assertEqual(store.next_unconfirmed(images, "vidB_000002"), None)  # nothing else left
        self.assertEqual(store.filtered_ids(images, "미확인 (재확인 필요)"), ["vidB_000002"])
        self.assertEqual(store.nearest_remaining(images, ["vidA_000001"], "vidB_000002"), "vidA_000001")

    def test_no_bulk_reset_or_overwrite_api_exists(self):
        public = [n for n in dir(store) if not n.startswith("_")]
        self.assertFalse([n for n in public if "reset" in n.lower() or "bulk" in n.lower() or "overwrite_all" in n.lower()])

    def test_lock_times_out_instead_of_corrupting(self):
        path = self.root / "annotations.json"
        with store.file_lock(path):
            with self.assertRaises(TimeoutError):
                with store.file_lock(path, timeout=0.2):
                    pass
        with store.file_lock(path):  # released afterwards
            pass


if __name__ == "__main__":
    unittest.main()
