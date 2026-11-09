"""Local real-model Qt smoke check. Creates new output folders; never changes labels."""
from __future__ import annotations
import json
import time
from datetime import datetime
from pathlib import Path
import cv2
from PySide6.QtWidgets import QApplication
from dashcam_cv.desktop import MainWindow, VideoWorker
from dashcam_cv import paths


def main():
    app = QApplication([])
    window = MainWindow()
    window.show()
    failures = []
    # Avoid modal dialogs during an automated check, but fail on every worker error.
    window.on_error = failures.append
    output = paths.output_dir() / ("desktop_check_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)

    def wait():
        end = time.monotonic() + 180
        while window.worker.isRunning() or not window.open_button.isEnabled():
            app.processEvents()
            if time.monotonic() > end:
                window.stop_work()
                window.worker.wait()
                raise TimeoutError("Desktop check timed out")
            time.sleep(.01)
        app.processEvents()
        if failures:
            raise RuntimeError(str(failures))

    source = paths.samples_dir() / "doha_night_rain_traffic.mkv"
    window.source = source
    window.filename.setText(source.name)
    window.launch(VideoWorker(source)); wait()
    assert window.timeline.frame_count > 30 and window.preview.isEnabled()
    window.slider.setValue(30)
    window.process(1); wait()
    assert len(window.last_images) == 2
    window.grab().save(str(output / "desktop_preview.png"))
    window.preset.setCurrentText("fast_night")
    assert not window.last_images, "settings must clear old results"
    window.process(2, output / "export"); wait()
    assert window.last_output == output / "export"
    cap = cv2.VideoCapture(str(output / "export/comparison.mp4"))
    decoded = 0
    while cap.read()[0]: decoded += 1
    cap.release()
    assert decoded == 2, decoded
    assert (output / "export/report.json").is_file()
    assert (output / "export/report.csv").is_file()
    report = json.loads((output / "export/report.json").read_text(encoding="utf-8"))
    assert report["run"]["frames"] == 2
    window.source = paths.samples_dir() / "maryland_day_traffic.mkv"
    window.timeline = None
    window.launch(VideoWorker(window.source)); wait()
    assert window.timeline.is_vfr and not window.save.isEnabled()
    result = {"preview": "passed", "export_decoded_frames": decoded,
              "settings_invalidation": "passed", "vfr_export_blocked": True,
              "device": str(window.detector.device), "output": str(output)}
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf-8")
    window.close()
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__": main()
