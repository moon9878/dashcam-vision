"""Qt Widgets demonstration UI; shares inference and export code with the web UI."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QThread, Signal, Slot, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QPushButton, QFileDialog, QComboBox, QSpinBox,
    QDoubleSpinBox, QSlider, QProgressBar, QMessageBox)

from . import paths
from .compare import (DetectionSettings, ComparisonSummary, CompareVideoWriter,
                      compare_frame, preprocessors, save_report)
from .detector import PretrainedDetector
from .enhancement import PRESETS
from .video import scan_timeline, iter_timed_frames


def runtime_root() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else paths.project_root()


class VideoWorker(QThread):
    loaded = Signal(object)
    frame = Signal(object)
    progress = Signal(int, str)
    saved = Signal(str)
    failed = Signal(str)

    def __init__(self, source, timeline=None, *, start=0, count=1, preset="fast_balanced",
                 confidence=0.25, imgsz=640, export=None, detector=None):
        super().__init__()
        self.source, self.timeline = Path(source), timeline
        self.start_frame, self.count = start, count
        self.preset, self.confidence, self.imgsz = preset, confidence, imgsz
        self.export, self.detector = export, detector
        self.paused = threading.Event()

    def run(self):
        writer = None
        succeeded = False
        try:
            if self.timeline is None:
                timeline = scan_timeline(self.source)
                if not timeline.frame_count:
                    raise ValueError("디코딩할 프레임이 없습니다.")
                if not self.isInterruptionRequested():
                    self.loaded.emit(timeline)
                return
            if self.export and (self.timeline.is_vfr or not self.timeline.timestamps_reliable):
                raise ValueError("VFR 또는 시각 정보가 불확실한 영상은 이 시연판에서 MP4 저장을 지원하지 않습니다.")
            if self.detector is None:
                self.progress.emit(0, "사전학습 모델과 연산 장치를 준비합니다…")
                model = runtime_root() / "yolo11n.pt"
                if not model.is_file():
                    raise FileNotFoundError(f"모델 파일을 실행 파일 옆에 넣어 주세요: {model}")
                self.detector = PretrainedDetector(str(model))
                self.detector.warmup(self.imgsz)
            settings = DetectionSettings.from_detector(self.detector, self.imgsz, self.confidence)
            configs = preprocessors(["original", self.preset])
            summary = ComparisonSummary(configs)
            total = min(self.count, self.timeline.frame_count - self.start_frame)
            if total <= 0:
                raise ValueError("처리할 프레임이 없습니다.")
            if self.export:
                self.export.mkdir(parents=True, exist_ok=False)
                writer = CompareVideoWriter(self.export / "comparison.mp4", 1000 / self.timeline.median_interval_ms)
            for ordinal, (index, stamp, bgr) in enumerate(iter_timed_frames(
                    self.source, self.timeline, start=self.start_frame, max_frames=total)):
                while self.paused.is_set() and not self.isInterruptionRequested():
                    self.msleep(40)
                if self.isInterruptionRequested():
                    return
                tick = time.perf_counter()
                result = compare_frame(bgr, self.detector, settings, configs,
                                       index=index, timestamp_ms=stamp, sequence_index=ordinal)
                if self.isInterruptionRequested():
                    return
                summary.add(result, keep_boxes=True)
                if writer:
                    writer.write(result)
                self.frame.emit(result)
                self.progress.emit(round((ordinal + 1) / total * 100),
                    f"{index + 1}/{self.timeline.frame_count} 프레임 · {stamp / 1000:.2f}초 · {settings.device}")
                if not writer and total > 1:
                    self.msleep(max(0, int(self.timeline.median_interval_ms - (time.perf_counter()-tick)*1000)))
            if summary.frames != total:
                raise RuntimeError("선택한 구간을 끝까지 디코딩하지 못했습니다.")
            if self.export:
                save_report(self.export, "report", settings=settings,
                    video_meta={"source": str(self.source), "vfr": self.timeline.is_vfr},
                    run_meta={"start": self.start_frame, "frames": summary.frames,
                              "enhancement_configs": {k: None if v is None else asdict(v) for k,v in configs.items()}},
                    detector_info=self.detector.describe(), summary=summary)
                self.saved.emit(str(self.export))
            succeeded = True
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if writer:
                writer.close(succeeded)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("블랙박스 영상 비교 · 데스크톱 시연판")
        self.resize(1280, 800)
        self.source = self.timeline = self.worker = self.detector = None
        self.last_output = None
        self.last_images = []
        self.closing = False
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel("블랙박스 화질 개선 + 자동 객체 탐지")
        title.setStyleSheet("font-size:24px;font-weight:bold;padding:12px")
        layout.addWidget(title)
        layout.addWidget(QLabel("사전학습 YOLO · 학습 없음 · 탐지 수는 정확도 지표가 아닙니다."))
        row = QHBoxLayout(); layout.addLayout(row)
        self.open_button = QPushButton("영상 열기")
        self.open_button.clicked.connect(self.open_video); row.addWidget(self.open_button)
        self.filename = QLabel("시연할 영상을 선택하세요"); row.addWidget(self.filename, 1)
        self.preset = QComboBox(); self.preset.addItems(["fast_balanced", "fast_night", "balanced", "night"])
        row.addWidget(QLabel("개선 방식")); row.addWidget(self.preset)
        self.conf = QDoubleSpinBox(); self.conf.setRange(.05,.95); self.conf.setSingleStep(.05); self.conf.setValue(.25)
        row.addWidget(QLabel("신뢰도")); row.addWidget(self.conf)
        self.imgsz = QComboBox(); self.imgsz.addItems(["640", "960", "1280"]); row.addWidget(self.imgsz)
        panes = QHBoxLayout(); layout.addLayout(panes, 1)
        self.views = []
        for label in ("원본 + 자동 탐지", "화질 개선 + 자동 탐지"):
            col = QVBoxLayout(); panes.addLayout(col)
            col.addWidget(QLabel(label))
            view = QLabel("영상을 열어 미리보기를 실행하세요")
            view.setAlignment(Qt.AlignmentFlag.AlignCenter); view.setMinimumSize(240,180)
            view.setStyleSheet("background:#101820;color:#c9d9e8;border-radius:8px")
            col.addWidget(view, 1); self.views.append(view)
        self.slider = QSlider(Qt.Orientation.Horizontal); self.slider.setRange(0,0); layout.addWidget(self.slider)
        self.position = QLabel("프레임 0")
        self.slider.valueChanged.connect(lambda v: self.position.setText(f"시작 프레임 {v}")); layout.addWidget(self.position)
        row = QHBoxLayout(); layout.addLayout(row)
        self.preview = QPushButton("현재 프레임 탐지"); self.preview.clicked.connect(lambda: self.process(1))
        self.play = QPushButton("탐지하며 재생"); self.play.clicked.connect(lambda: self.process(None))
        self.pause = QPushButton("일시정지"); self.pause.clicked.connect(self.toggle_pause)
        self.stop = QPushButton("중지"); self.stop.clicked.connect(self.stop_work)
        self.count = QSpinBox(); self.count.setRange(1,3000); self.count.setValue(30)
        self.save = QPushButton("선택 구간 저장"); self.save.clicked.connect(self.export_video)
        for item in (self.preview,self.play,self.pause,self.stop,QLabel("저장 프레임 수"),self.count,self.save): row.addWidget(item)
        self.output_button = QPushButton("결과 폴더 열기"); self.output_button.clicked.connect(self.open_output); row.addWidget(self.output_button)
        self.progressbar = QProgressBar(); layout.addWidget(self.progressbar)
        self.status = QLabel("준비 · fast_*는 bilateral, balanced/night는 NLM입니다. NLM은 처리 시간이 길 수 있습니다.")
        self.status.setWordWrap(True); layout.addWidget(self.status)
        self.preset.currentTextChanged.connect(self.clear_result)
        self.conf.valueChanged.connect(self.clear_result)
        self.imgsz.currentTextChanged.connect(self.clear_result)
        self.slider.valueChanged.connect(self.clear_result)
        self.busy(False)

    def clear_result(self, *_):
        self.last_images = []
        for view in self.views:
            view.clear(); view.setText("설정한 프레임에서 탐지를 실행하세요")

    def busy(self, active):
        ready = self.timeline is not None
        for widget in (self.open_button,self.preset,self.conf,self.imgsz,self.slider,self.count): widget.setEnabled(not active)
        for widget in (self.preview,self.play): widget.setEnabled(ready and not active)
        self.save.setEnabled(ready and not active and not self.timeline.is_vfr and self.timeline.timestamps_reliable if ready else False)
        self.pause.setEnabled(active and ready); self.stop.setEnabled(active)
        self.output_button.setEnabled(self.last_output is not None)

    def launch(self, worker):
        self.worker = worker
        self.busy(True); self.progressbar.setValue(0)
        worker.loaded.connect(self.on_loaded)
        worker.frame.connect(self.show_frame)
        worker.progress.connect(self.on_progress)
        worker.failed.connect(self.on_error)
        worker.saved.connect(self.on_saved)
        worker.finished.connect(self.on_finished)
        worker.start()

    @Slot()
    def open_video(self):
        file, _ = QFileDialog.getOpenFileName(self, "영상 선택", str(paths.samples_dir()), "영상 (*.mp4 *.mkv *.avi *.mov *.webm)")
        if file:
            self.source = Path(file); self.timeline = None; self.clear_result()
            self.filename.setText(self.source.name); self.status.setText("영상의 프레임과 시각 정보를 확인합니다…")
            self.launch(VideoWorker(self.source))

    @Slot(object)
    def on_loaded(self, timeline):
        self.timeline = timeline; self.slider.setRange(0,timeline.frame_count-1); self.slider.setValue(0)
        note = " · VFR/시각 불확실: 영상 저장 제한" if timeline.is_vfr or not timeline.timestamps_reliable else ""
        self.status.setText(f"{timeline.frame_count} 프레임 · {timeline.duration_s:.1f}초{note}")

    def process(self, count, export=None):
        if self.timeline is None or (self.worker and self.worker.isRunning()): return
        self.pause.setText("일시정지")
        self.launch(VideoWorker(self.source, self.timeline, start=self.slider.value(),
            count=count or self.timeline.frame_count-self.slider.value(), preset=self.preset.currentText(),
            confidence=self.conf.value(), imgsz=int(self.imgsz.currentText()), export=export, detector=self.detector))

    @Slot()
    def export_video(self):
        folder = QFileDialog.getExistingDirectory(self,"결과를 저장할 상위 폴더",str(paths.output_dir()))
        if folder:
            self.process(self.count.value(), Path(folder)/("desktop_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")))

    @Slot(object)
    def show_frame(self, result):
        self.last_images = []
        for pr in result.paths.values():
            rgb = cv2.cvtColor(pr.annotated, cv2.COLOR_BGR2RGB)
            h,w = rgb.shape[:2]
            self.last_images.append(QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy())
        self.paint_frames()

    def paint_frames(self):
        for view,image in zip(self.views,self.last_images):
            view.setPixmap(QPixmap.fromImage(image).scaled(view.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,event):
        super().resizeEvent(event); self.paint_frames()

    @Slot(int,str)
    def on_progress(self,value,text): self.progressbar.setValue(value); self.status.setText(text)

    @Slot(str)
    def on_error(self,text):
        self.status.setText(text); QMessageBox.warning(self,"처리 안내",text)

    @Slot(str)
    def on_saved(self,folder): self.last_output=Path(folder); self.status.setText(f"저장 완료: {folder}")

    @Slot()
    def on_finished(self):
        self.detector = self.worker.detector or self.detector
        self.busy(False); self.pause.setText("일시정지")
        if self.closing: self.close()

    @Slot()
    def toggle_pause(self):
        if self.worker:
            if self.worker.paused.is_set(): self.worker.paused.clear(); self.pause.setText("일시정지")
            else: self.worker.paused.set(); self.pause.setText("계속 재생")

    @Slot()
    def stop_work(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption(); self.worker.paused.clear()
            self.status.setText("현재 프레임 처리를 마친 뒤 중지합니다…")

    @Slot()
    def open_output(self):
        if self.last_output: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_output)))

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.closing=True; self.stop_work(); event.ignore()
        else: event.accept()


def main():
    if getattr(sys,"frozen",False):
        import os
        os.environ.setdefault("DASHCAM_DATA_ROOT",str(runtime_root()/"data"))
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow(); window.show()
    sys.exit(app.exec())
