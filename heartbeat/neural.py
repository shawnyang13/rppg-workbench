"""One bounded asynchronous neural job at a time, in a separate interpreter."""
from collections import deque
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

import cv2
import numpy as np

from .signal import Estimate, estimate_wave

ROOT = Path(__file__).resolve().parent.parent
NEURAL_PYTHON = ROOT / ".venv-neural" / "Scripts" / "python.exe"
MODELS = ["TSCAN.pure", "RhythmMamba.pure", "PhysNet.pure"]


def crop_face(frame, box, size=128):
    """1.2x bounding box, clamped to frame; no ROI overlays in model input."""
    h, w = frame.shape[:2]
    center = (box[:2] + box[2:]) / 2
    half = (box[2:] - box[:2]) * 0.6
    lo = np.floor(np.maximum(0, center - half) * [w, h]).astype(int)
    hi = np.ceil(np.minimum(1, center + half) * [w, h]).astype(int)
    if np.any(hi - lo < 8):
        return None
    return cv2.cvtColor(cv2.resize(frame[lo[1]:hi[1], lo[0]:hi[0]], (size, size),
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


class FaceBuffer:
    def __init__(self):
        self.frames = deque()

    def clear(self):
        self.frames.clear()

    def add(self, timestamp, crop, box):
        if self.frames and (timestamp <= self.frames[-1][0] or timestamp - self.frames[-1][0] > 0.5):
            self.clear()
        self.frames.append((timestamp, crop, box.copy()))
        while self.frames and timestamp - self.frames[0][0] > 15.1:
            self.frames.popleft()

    def snapshot(self, start):
        frames = [f for f in self.frames if f[0] >= start - 1e-6]
        return (np.array([f[0] for f in frames]), np.stack([f[1] for f in frames]),
                np.stack([f[2] for f in frames]))


class NeuralRunner(threading.Thread):
    def __init__(self, model, archive=None, source=None):
        super().__init__(daemon=True)
        self.model = model
        self.archive = Path(archive) if archive else None
        self.source = source
        self.jobs = queue.Queue(maxsize=1)
        self.events = queue.SimpleQueue()
        self.busy = threading.Event()
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.process = None
        self.temp = Path(tempfile.mkdtemp(prefix="heartbeat-neural-"))
        self.number = 0

    def submit(self, timestamps, faces, boxes, samples, traditional, generation, reason):
        if not self.ready.is_set() or self.busy.is_set() or self.stopped.is_set():
            return False
        self.busy.set()
        self.jobs.put((timestamps, faces, boxes, samples, traditional, generation, reason))
        return True

    def stop(self):
        self.stopped.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def read_message(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("神经网络进程已退出，请查看 artifacts/neural.log")
        return json.loads(line)

    def run(self):
        log_dir = ROOT / "artifacts"
        log_dir.mkdir(exist_ok=True)
        try:
            if not NEURAL_PYTHON.exists():
                raise RuntimeError("尚未安装神经网络环境，请运行 setup-neural.ps1")
            with (log_dir / "neural.log").open("a", encoding="utf-8") as log:
                log.write(f"\n=== Starting {self.model} / source={self.source} ===\n")
                log.flush()
                env = dict(os.environ, PYTHONIOENCODING="utf-8", KERAS_BACKEND="jax", JAX_PLATFORMS="cpu")
                self.process = subprocess.Popen(
                    [str(NEURAL_PYTHON), "-u", "-m", "heartbeat.neural_service", self.model],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                    encoding="utf-8", env=env, cwd=ROOT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                if self.stopped.is_set():
                    self.process.terminate()
                hello = self.read_message()
                if "error" in hello:
                    raise RuntimeError(hello["error"])
                self.metadata = hello["ready"]
                self.ready.set()
                self.events.put({"status": f"{self.model} 已加载 · CPU · 等待 15 秒窗口"})
                while not self.stopped.is_set():
                    try:
                        job = self.jobs.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    ts, faces, boxes, samples, traditional, generation, reason = job
                    try:
                        request_path = self.temp / "input.npz"
                        output_path = self.temp / "output.npz"
                        np.savez(request_path, timestamps=ts, faces=faces)
                        request = {"input": str(request_path), "output": str(output_path)}
                        self.process.stdin.write(json.dumps(request) + "\n")
                        self.process.stdin.flush()
                        response = self.read_message()
                        if "error" in response:
                            raise RuntimeError(response["error"])
                        with np.load(output_path, allow_pickle=False) as output:
                            raw = output["raw_bvp"].copy()
                            times = output["timestamps"].copy()
                            indices = output["source_frame_indices"].copy()
                        result = estimate_wave(raw, self.metadata["fps"])
                        if reason:
                            result.bpm, result.reason = None, reason
                        result.window_end = response["window_end"]
                        result.inference_ms = response["inference_ms"]
                        result.native_bpm = response["native_bpm"]
                        result.reason += f" · {self.model}"
                        comparison = dict(traditional, NN=result)
                        response["segment_id"] = generation
                        if self.archive:
                            self.save_archive(ts, faces, boxes, samples, raw, times, indices, response, comparison, reason)
                        self.events.put({"results": comparison, "generation": generation,
                                         "status": f"{self.model} · 窗口 {ts[0]:.1f}–{ts[-1]:.1f}s · 推理 {result.inference_ms:.0f}ms"})
                    except Exception as exc:
                        self.events.put({"error": str(exc), "generation": generation})
                    finally:
                        self.busy.clear()
        except Exception as exc:
            if not self.stopped.is_set():
                self.events.put({"error": str(exc)})
        finally:
            self.ready.clear()
            self.stop()
            if self.process:
                self.process.wait()
                self.process.stdout.close()
                self.process.stdin.close()
            self.cleanup()

    def cleanup(self):
        resolved = self.temp.resolve()
        if resolved.parent == Path(tempfile.gettempdir()).resolve() and resolved.name.startswith("heartbeat-neural-"):
            shutil.rmtree(resolved, ignore_errors=True)

    def save_archive(self, ts, faces, boxes, samples, raw, times, indices, response, comparison, reason):
        self.archive.mkdir(parents=True, exist_ok=True)
        stem = self.archive / f"window-{self.number:05d}"
        self.number += 1
        np.savez_compressed(stem.with_suffix(".npz"), faces=faces, timestamps=ts, face_boxes=boxes,
                            rgb_samples=samples, raw_bvp=raw, bvp_timestamps=times,
                            source_frame_indices=indices,
                            **{f"{k.lower()}_wave": v.wave for k, v in comparison.items()})
        response.update({"schema": 2, "input_crop": "MediaPipe bbox expanded 1.2x, clipped, RGB 128x128",
                         "source": self.source,
                         "traditional_roi": "forehead polygon", "shared_band_hz": [0.7, 3.5],
                         "quality_gate": reason, "has_reference_ppg": False,
                         "labels": "model predictions only; not ground truth",
                         "results": {k: {"bpm": v.bpm, "peak_fraction": v.quality, "reason": v.reason}
                                     for k, v in comparison.items()}})
        response.pop("output", None)
        stem.with_suffix(".json").write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
