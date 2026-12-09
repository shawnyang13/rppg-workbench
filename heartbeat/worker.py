import csv
import queue
import threading
import time
from datetime import datetime
import uuid
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PySide6.QtCore import QThread, Signal

from .model import ensure_model
from .camera import CameraFeed, CameraDevice
from .roi import FaceSelector, bbox, forehead
from .signal import PulseBuffer
from .neural import NeuralRunner, FaceBuffer, crop_face


class CaptureWorker(QThread):
    frame_ready = Signal(object)
    estimates_ready = Signal(object)
    status = Signal(str)
    failed = Signal(str)
    neural_status = Signal(str)

    def __init__(self, source, backend, export_path=None, neural_model=None, research=False, traditional_method="POS"):
        super().__init__()
        self.source, self.backend = source, backend
        self.export_path = export_path
        self.stop_event = threading.Event()
        self.commands = queue.SimpleQueue()
        # A single preview slot prevents a slow GUI accumulating video frames.
        self.preview_pending = threading.Event()
        self.camera_feed = None
        self.neural_model = neural_model
        self.research = research
        self.neural = None
        self.traditional_method = traditional_method

    def stop(self):
        self.stop_event.set()
        if self.camera_feed:
            self.camera_feed.stop()
        if self.neural:
            self.neural.stop()

    def drain_neural(self, generation, comparison_writer=None):
        snapshot = None
        if not self.neural:
            return snapshot
        while not self.neural.events.empty():
            event = self.neural.events.get()
            if "generation" in event and event["generation"] != generation:
                continue
            if "error" in event:
                self.neural_status.emit(event["error"])
            elif "status" in event:
                self.neural_status.emit(event["status"])
            if "results" in event:
                snapshot = event["results"]
                self.estimates_ready.emit(snapshot)
                if comparison_writer:
                    nn = snapshot["NN"]
                    comparison_writer.writerow([nn.window_end, self.neural_model,
                        snapshot["CHROM"].bpm, snapshot["POS"].bpm, nn.bpm, nn.native_bpm,
                        snapshot["CHROM"].quality, snapshot["POS"].quality, nn.quality,
                        nn.inference_ms, nn.reason])
        return snapshot

    def select(self, x, y):
        self.commands.put((x, y))

    def reset(self):
        self.commands.put("reset")

    def run(self):
        cap = None
        export = None
        detector = None
        comparison_file = None
        comparison_writer = None
        try:
            self.status.emit("正在加载人脸模型（首次使用需下载）…")
            model = ensure_model()
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO, num_faces=4,
                min_face_detection_confidence=0.6,
                min_face_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            detector = vision.FaceLandmarker.create_from_options(options)
            if self.neural_model:
                archive = None
                if self.research:
                    archive = Path(__file__).resolve().parent.parent / "research-data" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
                source_info = {"type": "camera" if isinstance(self.source, (int, CameraDevice)) else "video",
                               "source": str(self.source), "camera_backend": self.backend,
                               "selected_traditional": self.traditional_method}
                if isinstance(self.source, CameraDevice):
                    source_info.update({"camera_name": self.source.name, "camera_path": self.source.path,
                                        "camera_backend_id": self.source.backend})
                if isinstance(self.source, str) and Path(self.source).exists():
                    import hashlib
                    digest = hashlib.sha256()
                    with Path(self.source).open("rb") as source_file:
                        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                            digest.update(chunk)
                    source_info["sha256"] = digest.hexdigest()
                self.neural = NeuralRunner(self.neural_model, archive, source_info)
                self.neural_status.emit(f"正在加载 {self.neural_model}，首次编译可能较慢…")
                self.neural.start()
                deadline = time.monotonic() + 180
                while self.neural.is_alive() and not self.neural.ready.is_set() and not self.stop_event.is_set():
                    self.drain_neural(0)
                    if time.monotonic() > deadline:
                        self.neural.stop()
                        self.neural_status.emit("模型加载超时，可查看 artifacts/neural.log；传统算法仍可使用")
                        break
                    self.stop_event.wait(0.1)
                self.drain_neural(0)
                if self.stop_event.is_set():
                    return
            camera = isinstance(self.source, (int, CameraDevice))
            if camera:
                api = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF, "AUTO": cv2.CAP_ANY}[self.backend]
                self.camera_feed = CameraFeed(self.source, api)
                self.camera_feed.start()
            else:
                cap = cv2.VideoCapture(self.source)
            if not camera and not cap.isOpened():
                raise RuntimeError("无法打开所选视频，请检查文件是否可读。")
            nominal_fps = 30 if camera else cap.get(cv2.CAP_PROP_FPS)
            if not camera and not (0 < nominal_fps < 500):
                raise RuntimeError("无法读取视频帧率，请先转换为带有效时间轴的视频。")
            if self.export_path:
                export = Path(self.export_path).open("w", newline="", encoding="utf-8-sig")
                writer = csv.writer(export)
                writer.writerow(["time_s", "r", "g", "b", "motion", "usable_fraction",
                                 "chrom_bpm", "pos_bpm", "chrom_peak_fraction", "pos_peak_fraction", "state"])
                if self.neural_model:
                    comparison_file = Path(self.export_path).with_suffix(".comparison.csv").open("w", newline="", encoding="utf-8-sig")
                    comparison_writer = csv.writer(comparison_file)
                    comparison_writer.writerow(["window_end_s", "model", "chrom_bpm", "pos_bpm", "nn_bpm", "nn_native_bpm",
                                                "chrom_peak_fraction", "pos_peak_fraction", "nn_peak_fraction", "inference_ms", "nn_state"])
            buffer = PulseBuffer()
            face_buffer = FaceBuffer()
            generation = 0
            aligned_nn = False
            selector = FaceSelector()
            previous_points = None
            last_time = None
            last_ms = -1
            count = 0
            start = time.perf_counter()
            last_report = -1.0
            results = None
            while not self.stop_event.is_set():
                if camera:
                    item = self.camera_feed.read()
                    if item is None:
                        break
                    arrival, frame = item
                    ok = True
                else:
                    ok, frame = cap.read()
                if not ok:
                    if camera:
                        raise RuntimeError("摄像头取帧中断，请停止后重新启动。")
                    self.status.emit("视频播放结束")
                    if self.neural:
                        if self.neural.busy.is_set():
                            self.neural_status.emit("视频已读完，正在完成最后一个推理窗口…")
                        while self.neural.busy.is_set() and not self.stop_event.is_set():
                            self.drain_neural(generation, comparison_writer)
                            self.stop_event.wait(0.1)
                        self.drain_neural(generation, comparison_writer)
                    break
                if frame.shape[1] > 960:
                    frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
                timestamp = arrival - start if camera else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                # Decoders without PTS commonly return zero for every frame.
                if not camera and (not np.isfinite(timestamp) or (last_time is not None and timestamp <= last_time)):
                    timestamp = count / nominal_fps
                    if last_time is not None:
                        timestamp = max(timestamp, last_time + 1 / nominal_fps)
                last_time = timestamp
                ms = max(last_ms + 1, round(timestamp * 1000))
                last_ms = ms
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                detected = detector.detect_for_video(image, ms)
                faces = [np.array([(p.x, p.y) for p in face]) for face in detected.face_landmarks]
                boxes = [bbox(face) for face in faces]
                click = None
                while not self.commands.empty():
                    command = self.commands.get()
                    if isinstance(command, str):
                        selector = FaceSelector()
                    else:
                        click = np.asarray(command)
                    buffer.clear()
                    face_buffer.clear()
                    generation += 1
                    aligned_nn = False
                    results = None
                    previous_points = None
                    self.estimates_ready.emit(None)
                selected = selector.choose(boxes, click)
                h, w = frame.shape[:2]
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 210, 110) if i == selected else (130, 130, 130), 1)
                # Extract from the untouched image, before drawing the ROI.
                clean = cv2.cvtColor(image.numpy_view(), cv2.COLOR_RGB2BGR)
                rgb = None
                usable, motion = 0.0, 0.0
                if selected is not None:
                    points = faces[selected]
                    rgb, polygon, usable = forehead(clean, points)
                    if previous_points is not None:
                        scale = max(np.linalg.norm(boxes[selected][2:] - boxes[selected][:2]), 1e-6)
                        motion = float(np.linalg.norm(points[[10, 9, 103, 332]] - previous_points, axis=1).mean() / scale)
                    previous_points = points[[10, 9, 103, 332]].copy()
                    cv2.polylines(frame, [cv2.convexHull(polygon)], True, (50, 235, 230), 2)
                if rgb is None:
                    buffer.clear()
                    face_buffer.clear()
                    generation += 1
                    aligned_nn = False
                    previous_points = None
                    results = None
                    state = "未检测到目标，点击人脸重新选定" if selector.target is not None else "请点击选择人脸" if faces else "未检测到人脸"
                else:
                    # A long input gap invalidates previous displayed estimates too.
                    gap = bool(buffer.samples and timestamp - buffer.samples[-1][0] > 0.5)
                    buffer.add(timestamp, rgb, motion, usable)
                    if gap:
                        face_buffer.clear()
                        generation += 1
                        aligned_nn = False
                        results = None
                        self.estimates_ready.emit(None)
                    if self.neural_model:
                        crop = crop_face(clean, boxes[selected])
                        if crop is not None:
                            face_buffer.add(timestamp, crop, boxes[selected])
                    update = buffer.analyse()
                    if update is not None:
                        results = update
                        if not aligned_nn:
                            self.estimates_ready.emit(results)
                        if self.neural and self.neural.ready.is_set() and not self.neural.busy.is_set() and face_buffer.frames:
                            ts, crops, crop_boxes = face_buffer.snapshot(buffer.samples[0][0])
                            if len(ts) == len(buffer.samples):
                                self.neural.submit(ts, crops, crop_boxes, np.asarray(buffer.samples),
                                                   dict(results), generation, buffer.quality_reason())
                    if buffer.duration < 14.9:
                        state = f"采集中 {buffer.duration:.1f} / 15 秒"
                    else:
                        state = " · ".join(f"{name}: {result.reason}" for name, result in (results or {}).items())
                    if export:
                        writer.writerow([f"{timestamp:.6f}", *rgb, motion, usable,
                                         results['CHROM'].bpm if results else '', results['POS'].bpm if results else '',
                                         results['CHROM'].quality if results else '', results['POS'].quality if results else '', state])
                if rgb is None:
                    self.estimates_ready.emit(None)
                if self.drain_neural(generation, comparison_writer) is not None:
                    aligned_nn = True
                if timestamp - last_report > 0.25:
                    self.status.emit(f"{state}  |  t={timestamp:.1f}s  |  有效像素 {usable:.0%}")
                    last_report = timestamp
                if not self.preview_pending.is_set():
                    self.preview_pending.set()
                    self.frame_ready.emit(frame.copy())
                count += 1
                if not camera:
                    # Replay at media speed, with an interruptible wait.
                    self.stop_event.wait(max(0, timestamp - (time.perf_counter() - start)))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if self.neural:
                self.neural.stop()
                self.neural.join(timeout=10)
            if detector is not None:
                detector.close()
            if cap is not None:
                cap.release()
            if self.camera_feed:
                self.camera_feed.stop()
                # Do not allow another session while the driver still owns the device.
                self.camera_feed.join()
            if export is not None:
                export.close()
            if comparison_file is not None:
                comparison_file.close()
