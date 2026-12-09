import sys

import cv2
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QCheckBox,
    QVBoxLayout, QWidget)

from .worker import CaptureWorker
from .neural import MODELS, NEURAL_PYTHON
from .camera import list_cameras, camera_labels


class VideoLabel(QLabel):
    selected = Signal(float, float)

    def __init__(self):
        super().__init__("摄像头 / 视频预览\n点击画面中的人脸选择目标")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.source_pixmap = None
        self.setStyleSheet("background:#101827;color:#93a4be;border-radius:8px;")

    def set_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.source_pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy())
        self.refresh()

    def refresh(self):
        if self.source_pixmap:
            self.setPixmap(self.source_pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def mousePressEvent(self, event):
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return
        x = (event.position().x() - (self.width() - pix.width()) / 2) / pix.width()
        y = (event.position().y() - (self.height() - pix.height()) / 2) / pix.height()
        if 0 <= x <= 1 and 0 <= y <= 1:
            self.selected.emit(x, y)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.video_path = None
        self.export_path = None
        self.setWindowTitle("Video Heart Beat · 传统 / 神经网络对照")
        self.resize(1360, 850)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel("VIDEO HEART BEAT     传统算法 / Neural")
        title.setStyleSheet("font-size:22px;font-weight:600;padding:12px 0;")
        layout.addWidget(title)
        row = QHBoxLayout()
        self.source = QComboBox()
        self.source.addItems(["摄像头", "视频文件"])
        self.camera = QComboBox()
        self.camera.setMinimumWidth(230)
        self.refresh_button = QPushButton("刷新设备")
        self.refresh_button.clicked.connect(self.refresh_cameras)
        self.backend = QComboBox()
        self.backend.addItems(["DSHOW", "MSMF", "AUTO"])
        self.open_button = QPushButton("选择视频")
        self.open_button.clicked.connect(self.open_video)
        self.export_button = QPushButton("导出 CSV…")
        self.export_button.clicked.connect(self.choose_export)
        self.start_button = QPushButton("开始")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.reset_button = QPushButton("重选 / 重新采集")
        self.reset_button.clicked.connect(self.reset)
        for widget in (self.source, self.camera, self.refresh_button, self.backend, self.open_button, self.export_button,
                       self.start_button, self.stop_button, self.reset_button):
            row.addWidget(widget)
        layout.addLayout(row)
        neural_row = QHBoxLayout()
        neural_row.addWidget(QLabel("传统算法"))
        self.traditional = QComboBox()
        self.traditional.addItems(["POS", "CHROM"])
        neural_row.addWidget(self.traditional)
        neural_row.addWidget(QLabel("神经网络（CPU）"))
        self.neural_model = QComboBox()
        self.neural_model.addItems(["关闭", *MODELS])
        self.neural_model.setCurrentText("RhythmMamba.pure")
        self.research = QCheckBox("保存研究样本（人脸裁剪 + RGB + 模型输出）")
        self.research.setToolTip("保存到 research-data/；这些是预测结果，不是参考 PPG 标签")
        neural_row.addWidget(self.neural_model)
        neural_row.addWidget(self.research)
        neural_row.addStretch()
        layout.addLayout(neural_row)
        self.file_label = QLabel("按名称选择摄像头；请保持额头无遮挡、光线稳定")
        layout.addWidget(self.file_label)
        grid = QGridLayout()
        self.preview = VideoLabel()
        self.preview.selected.connect(self.select_face)
        grid.addWidget(self.preview, 0, 0, 3, 1)
        self.values = {}
        self.curves, self.spectra = {}, {}
        cards = QHBoxLayout()
        for method, color in (("TRAD", "#72b7ff"), ("NN", "#f4b76b")):
            value = QLabel(f"{method}\n— BPM\n等待采集")
            value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            value.setMinimumHeight(105)
            value.setWordWrap(True)
            value.setStyleSheet(f"background:#172337;color:{color};border-radius:8px;font-size:16px;padding:10px;")
            cards.addWidget(value)
            self.values[method] = value
        grid.addLayout(cards, 0, 1)
        pg.setConfigOptions(antialias=True)
        self.wave_plot = pg.PlotWidget(title="脉搏波形（标准化）")
        self.wave_plot.setLabel("bottom", "窗口内时间", units="s")
        self.spectrum_plot = pg.PlotWidget(title="频谱（各算法峰值归一化）")
        self.spectrum_plot.setLabel("bottom", "脉率", units="BPM")
        self.spectrum_plot.setXRange(42, 210)
        for plot in (self.wave_plot, self.spectrum_plot):
            plot.setBackground("#101827")
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.addLegend()
        for method, color in (("TRAD", "#72b7ff"), ("NN", "#f4b76b")):
            self.curves[method] = self.wave_plot.plot(pen=pg.mkPen(color, width=1.5), name=method)
            self.spectra[method] = self.spectrum_plot.plot(pen=pg.mkPen(color, width=1.5), name=method)
        grid.addWidget(self.wave_plot, 1, 1)
        grid.addWidget(self.spectrum_plot, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid, 1)
        self.state = QLabel("就绪 · 首次加载模型需要网络，之后可离线使用")
        self.state.setWordWrap(True)
        layout.addWidget(self.state)
        self.neural_state = QLabel("默认 POS + RhythmMamba · 相同 15 秒窗口，CPU 推理可能延迟更新" if NEURAL_PYTHON.exists()
                                  else "神经网络需先运行 setup-neural.ps1 安装；也可选择关闭")
        self.neural_state.setWordWrap(True)
        layout.addWidget(self.neural_state)
        layout.addWidget(QLabel("传统方法：额头 RGB；神经网络：同一人脸图像。统一频带与质量门限；模型输出不作为真值。"))
        self.setStyleSheet("QMainWindow,QWidget{background:#0b1220;color:#e4ecf8;font-size:13px;} QPushButton,QComboBox,QSpinBox{background:#22324b;padding:7px;border:1px solid #334862;border-radius:4px;} QPushButton:disabled{color:#64748b;}")
        self.traditional.currentTextChanged.connect(self.refresh_method_labels)
        self.neural_model.currentTextChanged.connect(self.refresh_method_labels)
        self.backend.currentTextChanged.connect(self.refresh_cameras)
        self.refresh_method_labels()
        self.refresh_cameras()

    def refresh_cameras(self):
        previous = self.camera.currentData()
        self.camera.clear()
        try:
            devices = list_cameras(self.backend.currentText())
            for label, device in zip(camera_labels(devices), devices):
                self.camera.addItem(label, device)
                self.camera.setItemData(self.camera.count() - 1, device.path, Qt.ItemDataRole.ToolTipRole)
            if previous:
                for i, device in enumerate(devices):
                    if device.identity == previous.identity:
                        self.camera.setCurrentIndex(i)
                        break
            if not devices:
                self.camera.addItem("未检测到摄像头，请刷新设备", None)
        except Exception as exc:
            self.camera.addItem("无法读取摄像头列表", None)
            self.state.setText(f"摄像头枚举失败：{exc}")

    def method_names(self):
        return {"TRAD": self.traditional.currentText(), "NN": self.neural_model.currentText()}

    def refresh_method_labels(self):
        names = self.method_names()
        for plot, curves in ((self.wave_plot, self.curves), (self.spectrum_plot, self.spectra)):
            plot.plotItem.legend.clear()
            for key, curve in curves.items():
                curve.opts['name'] = names[key]
                plot.plotItem.legend.addItem(curve, names[key])
        self.update_results(None)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        if path:
            self.video_path = path
            self.source.setCurrentIndex(1)
            self.file_label.setText(path)

    def choose_export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出本次 RGB 与 A/B 结果", "session.csv", "CSV (*.csv)")
        if path:
            self.export_path = path
            self.export_button.setText("CSV 已选")
            self.export_button.setToolTip(path)

    def start(self):
        if self.source.currentIndex() == 1 and not self.video_path:
            self.open_video()
            if not self.video_path:
                return
        self.update_results(None)
        source = self.camera.currentData() if self.source.currentIndex() == 0 else self.video_path
        if source is None:
            QMessageBox.information(self, "请选择摄像头", "没有可用的摄像头，请连接设备并点击“刷新设备”。")
            return
        model = self.neural_model.currentText() if self.neural_model.currentIndex() else None
        if self.research.isChecked() and not model:
            QMessageBox.information(self, "请选择模型", "保存研究样本需要先选择神经网络模型。")
            return
        self.neural_state.setText(f"准备加载 {model}" if model else "神经网络已关闭")
        self.worker = CaptureWorker(source, self.backend.currentText(), self.export_path, model,
                                    self.research.isChecked(), self.traditional.currentText())
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.estimates_ready.connect(self.update_results)
        self.worker.status.connect(self.state.setText)
        self.worker.neural_status.connect(self.neural_state.setText)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.finished)
        self.set_running(True)
        self.worker.start()

    def set_running(self, running):
        for widget in (self.source, self.camera, self.refresh_button, self.backend, self.open_button, self.export_button,
                       self.start_button, self.traditional, self.neural_model, self.research):
            widget.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.stop_button.setEnabled(False)
            self.state.setText("正在停止，等待当前帧处理结束…")

    def finished(self):
        self.set_running(False)
        if self.state.text().startswith("正在停止"):
            self.state.setText("已停止 · 采集资源已释放")
        if self.neural_state.text().startswith("视频已读完"):
            self.neural_state.setText("本次神经网络对照已结束 · 图表保留最后一个完成的共同窗口")
        # Each new run needs an explicit export destination to avoid overwrites.
        self.export_path = None
        self.export_button.setText("导出 CSV…")
        self.worker.deleteLater()
        self.worker = None

    def show_frame(self, frame):
        self.preview.set_frame(frame)
        if self.worker:
            self.worker.preview_pending.clear()

    def select_face(self, x, y):
        if self.worker:
            self.worker.select(x, y)

    def reset(self):
        if self.worker:
            self.worker.reset()
        self.update_results(None)

    def update_results(self, results):
        import numpy as np
        names = self.method_names()
        for method in self.values:
            result_key = names[method] if method == "TRAD" else "NN"
            result = results.get(result_key) if results else None
            bpm = f"{result.bpm:.1f}" if result and result.bpm is not None else "—"
            detail = f"{result.reason} · 峰能量占比 {result.quality:.0%}" if result else "等待有效窗口"
            if result and result.window_end is not None:
                detail += f"\n窗口截止 {result.window_end:.1f}s"
            heading = f"传统 · {names[method]}" if method == "TRAD" else f"NN · {names[method]}"
            self.values[method].setText(f"{heading}\n{bpm} BPM\n{detail}")
            wave = result.wave if result else np.empty(0)
            self.curves[method].setData(np.linspace(0, 15, len(wave)), wave)
            self.spectra[method].setData(result.frequencies if result else [], result.power if result else [])

    def show_error(self, message):
        self.state.setText(message)
        QMessageBox.warning(self, "无法继续采集", message)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.stop()
            event.ignore()
            # No terminate(): MediaPipe/OpenCV resources must close in their thread.
            self.worker.finished.connect(self.close)
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
