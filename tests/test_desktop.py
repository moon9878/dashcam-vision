"""Native UI control and worker lifecycle regression checks (optional desktop extra)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

try:
    from PySide6.QtWidgets import QApplication
    from dashcam_cv.desktop import MainWindow, VideoWorker
    from dashcam_cv.video import Timeline
    HAS_QT = True
except ImportError:
    HAS_QT = False


@unittest.skipUnless(HAS_QT, "install requirements-desktop.txt to check the native UI")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_no_processing_before_video_and_vfr_export_disabled(self):
        window = MainWindow()
        self.assertFalse(window.play.isEnabled())
        window.on_loaded(Timeline(np.array([0.,33.,66.]),30,3))
        window.busy(False)
        self.assertTrue(window.save.isEnabled())
        window.on_loaded(Timeline(np.array([0.,33.,150.]),30,3))
        window.busy(False)
        self.assertTrue(window.play.isEnabled())
        self.assertFalse(window.save.isEnabled())
        window.close()

    def test_vfr_export_fails_before_model_load_or_file_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)/"new-output"
            worker = VideoWorker("fake.mp4",Timeline(np.array([0.,33.,150.]),30,3),export=destination)
            failures = []
            worker.failed.connect(failures.append)
            with patch("dashcam_cv.desktop.PretrainedDetector") as detector:
                worker.run()
            self.assertEqual(len(failures),1)
            detector.assert_not_called()
            self.assertFalse(destination.exists())

    def test_setting_changes_clear_previous_images(self):
        window = MainWindow()
        window.last_images = [object()]
        window.conf.setValue(.5)
        self.assertEqual(window.last_images,[])
        window.close()


if __name__ == "__main__": unittest.main()
