"""Regression tests for how saved evaluation reports are labelled, invalidated and re-opened.

All data is synthetic (temp folders); the real annotations and result folders are never touched.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashcam_cv import annotation_store as store
from dashcam_cv import eval_runner
from test_eval_runner import CAR, FRAMES, make_dataset, run

TWO_BOXES = [{"class": "car", "xyxy": [1, 1, 30, 30]}, {"class": "person", "xyxy": [35, 5, 45, 25]}]
HUMAN2 = [{"id": "vidA_000000", "state": "human", "boxes": TWO_BOXES}, {"id": "vidA_000001", "state": "human", "boxes": [CAR]}]
ALL_REVIEWED = [{"id": "vidA_000000", "state": "human", "boxes": [CAR]}, {"id": "vidA_000001", "state": "ai", "boxes": [CAR]}]
DETS = ((0, .9, [1, 1, 30, 30]), (1, .8, [35, 5, 45, 25]))


def load(out):
    return json.loads((out / "evaluation.json").read_text(encoding="utf-8"))


def edit_annotations(root, fn):
    p = root / "annotations.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    fn(data["images"])
    p.write_text(json.dumps(data), encoding="utf-8")


def as_old_report(root, out, schema=2):
    """Rewrite a fresh report into the pre-fix format (no protocol info, no snapshot, legacy fingerprint)."""
    rep = load(out)
    items = [i for i in store.load(root)["images"] if i["id"] in rep["selection"]["frame_ids_used"]]
    for k in ("protocol_warning", "label_protocol", "result_kind"):
        rep.pop(k, None)
    rep["selection"].pop("label_protocol", None)
    rep["ground_truth"].pop("boxes_snapshot", None)
    rep["ground_truth"].pop("label_protocol_by_frame", None)
    rep["ground_truth"]["subset_sha256"] = eval_runner.subset_fingerprint(items, legacy=True)
    rep["schema_version"] = schema
    (out / "evaluation.json").write_text(json.dumps(rep), encoding="utf-8")
    return rep


class AiIncludedFullTests(unittest.TestCase):  # issue 2
    def test_full_with_ai_reference_is_preliminary_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", ALL_REVIEWED)
            out = run(root, eval_runner.FULL, allow_ai_reference=True)
            rep = load(out)
            self.assertTrue(rep["ai_reference_included"])
            self.assertTrue(rep["is_preliminary"])
            self.assertNotEqual(rep["title"], eval_runner.MODE_TITLES[eval_runner.FULL])
            self.assertIn("AI", rep["title"])
            self.assertIn("예비", rep["title"])
            self.assertTrue(rep["scope_warning"] and rep["reference_warning"])
            self.assertTrue(out.name.startswith("evaluation_full_ai_included_"))
            self.assertEqual(rep["result_kind"], "full_ai_included")

    def test_full_with_only_human_labels_stays_a_full_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", [{"id": "vidA_000000", "state": "human", "boxes": [CAR]}])
            out = run(root, eval_runner.FULL)
            rep = load(out)
            self.assertFalse(rep["is_preliminary"])
            self.assertTrue(out.name.startswith("evaluation_20") or out.name.startswith("evaluation_2"))
            self.assertEqual(rep["title"], eval_runner.MODE_TITLES[eval_runner.FULL])

    def test_old_inconsistent_report_is_displayed_as_preliminary(self):
        old = {"mode": "full", "is_preliminary": False, "ai_reference_included": True, "title": eval_runner.MODE_TITLES["full"], "selection": {"by_label_source": {"human": 1, "ai_reference": 1}}}
        self.assertTrue(eval_runner.report_is_preliminary(old))
        self.assertIn("AI", eval_runner.report_title(old))


class LabelProtocolInvalidationTests(unittest.TestCase):  # issues 1 and 3
    def test_protocol_change_alone_invalidates_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            out = run(root, eval_runner.PRELIM_HUMAN, detections=DETS)
            rep = load(out)
            self.assertEqual(eval_runner.staleness(rep, root), [])
            self.assertEqual(rep["selection"]["label_protocol"]["legacy"], 2)
            edit_annotations(root, lambda imgs: [i.update(label_protocol=store.LABEL_PROTOCOL) for i in imgs])  # boxes/states unchanged
            reasons = eval_runner.staleness(rep, root)
            self.assertTrue(any("라벨 기준" in r for r in reasons), reasons)

    def test_rule_version_change_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            rep = load(run(root, eval_runner.PRELIM_HUMAN, detections=DETS))
            rep["label_protocol"]["current_rule"] = "all_visible_v0"
            self.assertTrue(any("라벨 규칙" in r for r in eval_runner.staleness(rep, root)))

    def test_old_report_without_protocol_info_is_unknown_and_checked_with_old_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            out = run(root, eval_runner.PRELIM_HUMAN, detections=DETS)
            rep = as_old_report(root, out)
            state, msg = eval_runner.report_protocol(rep)
            self.assertEqual(state, "unknown")
            self.assertIn("이전 기준 또는 기준 미상", msg)
            self.assertEqual(eval_runner.staleness(rep, root), [])  # unchanged labels: old-style fingerprint still matches
            edit_annotations(root, lambda imgs: imgs[0]["boxes"].pop())
            self.assertTrue(eval_runner.staleness(rep, root))

    def test_old_report_is_invalid_once_current_protocol_frames_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            rep = as_old_report(root, run(root, eval_runner.PRELIM_HUMAN, detections=DETS))
            edit_annotations(root, lambda imgs: [i.update(label_protocol=store.LABEL_PROTOCOL) for i in imgs])
            self.assertTrue(eval_runner.staleness(rep, root))

    def test_saving_through_the_store_changes_the_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            rep = load(run(root, eval_runner.PRELIM_HUMAN, detections=DETS))
            data = store.load(root)
            item = next(i for i in data["images"] if i["id"] == "vidA_000000")
            store.save_frame(root, item["id"], item["boxes"], expected_revision=store.record_revision(item), allow_human_overwrite=True)  # same boxes, new rule
            self.assertTrue(eval_runner.staleness(rep, root))


class CaseViewSnapshotTests(unittest.TestCase):  # issue 4
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_dataset(Path(self.tmp.name) / "d", HUMAN2)
        self.out = run(self.root, eval_runner.PRELIM_HUMAN, detections=DETS)
        self.rep = load(self.out)
        self.original = copy.deepcopy(self.rep["ground_truth"]["boxes_snapshot"])

    def tearDown(self):
        self.tmp.cleanup()

    def by_id(self):
        return {i["id"]: i for i in store.load(self.root)["images"]}

    def test_snapshot_is_saved_and_matches_match_indices(self):
        snap = self.rep["ground_truth"]["boxes_snapshot"]
        self.assertEqual(snap["vidA_000000"], TWO_BOXES)
        for rec in self.rep["frames"]:
            for m in rec["matches"].values():
                for _, g, _ in m["tp"]:
                    self.assertLess(g, len(snap[rec["image_id"]]))

    def test_snapshot_survives_delete_reorder_and_class_change(self):
        def mutate(imgs):
            imgs[0]["boxes"] = [{"class": "bus", "xyxy": [5, 5, 9, 9]}]  # deleted one, reordered/changed the rest
            imgs[1]["boxes"] = []
        edit_annotations(self.root, mutate)
        boxes, note = eval_runner.case_ground_truth(self.rep, self.by_id())
        self.assertEqual(boxes, self.original)
        self.assertIn("스냅샷", note)

    def test_old_report_without_snapshot_is_restricted_after_labels_change(self):
        rep = as_old_report(self.root, self.out)
        boxes, _ = eval_runner.case_ground_truth(rep, self.by_id())
        self.assertIsNotNone(boxes)  # unchanged labels: provably the same
        edit_annotations(self.root, lambda imgs: imgs[0]["boxes"].clear())
        boxes, reason = eval_runner.case_ground_truth(rep, self.by_id())
        self.assertIsNone(boxes)
        self.assertIn("과거 기록", reason)

    def test_old_report_with_vanished_frame_is_restricted_not_crashing(self):
        rep = as_old_report(self.root, self.out)
        edit_annotations(self.root, lambda imgs: imgs.pop(0))
        boxes, reason = eval_runner.case_ground_truth(rep, self.by_id())
        self.assertIsNone(boxes)
        self.assertTrue(reason)


class ValidateReportTests(unittest.TestCase):
    def test_bad_reports_are_rejected_without_exceptions(self):
        for bad in (None, [], {}, {"status": "completed"}, {"status": "x", "mode": "full", "selection": [], "ground_truth": {}}):
            self.assertTrue(eval_runner.validate_report(bad))

    def test_real_report_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            self.assertIsNone(eval_runner.validate_report(load(run(root, eval_runner.PRELIM_HUMAN, detections=DETS))))


def _app():
    import streamlit as st
    from dashcam_cv import eval_ui

    eval_ui.render_evaluation_tab(lambda: None)


class ResultsScreenTests(unittest.TestCase):
    def open(self, root):
        at = AppTest.from_function(_app, default_timeout=60)
        at.session_state["ev_dataset"] = str(root)
        at.run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    def texts(self, at):
        return " ".join([m.value for m in at.markdown] + [w.value for w in at.warning] + [e.value for e in at.error] + [i.value for i in at.info])

    def test_old_result_shows_protocol_warning_and_hides_tables_until_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            as_old_report(root, run(root, eval_runner.PRELIM_HUMAN, detections=DETS))
            at = self.open(root)
            self.assertIn("이전 기준 또는 기준 미상", self.texts(at))
            self.assertFalse([d for d in at.dataframe if "Precision" in d.value.columns])  # only the timing table is shown
            box = next(c for c in at.checkbox if "성능 표를 표시" in c.label)
            box.check().run()
            self.assertFalse(at.exception)
            self.assertTrue([d for d in at.dataframe if "Precision" in d.value.columns])

    def test_changed_labels_restrict_case_view_of_old_report_but_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            as_old_report(root, run(root, eval_runner.PRELIM_HUMAN, detections=DETS))
            edit_annotations(root, lambda imgs: [i.update(boxes=[]) for i in imgs])
            at = self.open(root)
            next(c for c in at.checkbox if "이전 결과를 확인" in c.label).check().run()
            next(c for c in at.checkbox if "성능 표를 표시" in c.label).check().run()
            self.assertFalse(at.exception, [e.value for e in at.exception])
            text = self.texts(at)
            self.assertIn("과거 기록", text)
            self.assertIn("제한", text)

    def test_corrupt_and_incomplete_reports_do_not_stop_the_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp) / "d", HUMAN2)
            (root / "evaluation_prelim_human_20990101T000000_000000Z").mkdir()
            (root / "evaluation_prelim_human_20990101T000000_000000Z" / "evaluation.json").write_text("{not json", encoding="utf-8")
            at = self.open(root)
            self.assertIn("읽을 수 없습니다", self.texts(at))
            (root / "evaluation_prelim_human_20990101T000000_000000Z" / "evaluation.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            at = self.open(root)
            self.assertIn("형식이 올바르지 않아", self.texts(at))


if __name__ == "__main__":
    unittest.main()
