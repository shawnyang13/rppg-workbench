"""Read cameras continuously so inference never builds up a driver backlog."""
import queue
import threading
import time
from dataclasses import dataclass
import hashlib

import cv2


@dataclass(frozen=True)
class CameraDevice:
    name: str
    index: int
    backend: int
    path: str

    @property
    def identity(self):
        return self.path.casefold().removeprefix('@device:pnp:') if self.path else f'{self.backend}:{self.name}:{self.index}'


def list_cameras(backend="DSHOW"):
    from cv2_enumerate_cameras import enumerate_cameras
    apis = {"DSHOW": [cv2.CAP_DSHOW], "MSMF": [cv2.CAP_MSMF],
            "AUTO": [cv2.CAP_DSHOW, cv2.CAP_MSMF]}[backend]
    devices = []
    seen = set()
    for api in apis:
        for info in enumerate_cameras(api):
            device = CameraDevice(info.name, info.index, info.backend, info.path or "")
            if device.identity not in seen:
                devices.append(device)
                seen.add(device.identity)
    return devices


def camera_labels(devices):
    labels = []
    for device in devices:
        label = device.name
        if sum(d.name == device.name for d in devices) > 1:
            label += " · " + hashlib.sha256(device.identity.encode()).hexdigest()[:6]
        labels.append(label)
    return labels


def resolve_camera(device):
    """Re-enumerate by stable path so device reorder cannot select another camera."""
    backend = "DSHOW" if device.backend == cv2.CAP_DSHOW else "MSMF"
    devices = list_cameras(backend)
    if not device.path:
        matches = [d for d in devices if d.name == device.name]
        if len(matches) == 1:
            return matches[0]
        raise RuntimeError("无法唯一识别同名摄像头，请刷新设备或切换后端。")
    for current in devices:
        if current.identity == device.identity:
            return current
    raise RuntimeError(f"摄像头“{device.name}”已断开或设备列表已变化，请刷新设备后重新选择。")


class CameraFeed(threading.Thread):
    def __init__(self, device, api):
        super().__init__(daemon=True)
        self.device, self.api = device, api
        self.stopped = threading.Event()
        self.frames = queue.Queue(maxsize=1)
        self.error = None

    def run(self):
        try:
            if isinstance(self.device, CameraDevice):
                device = resolve_camera(self.device)
                cap = cv2.VideoCapture(device.index, device.backend)
            else:
                cap = cv2.VideoCapture(self.device, self.api)
        except Exception as exc:
            self.error = str(exc)
            return
        try:
            if not cap.isOpened():
                raise RuntimeError("无法打开所选摄像头，请刷新设备、检查占用情况或切换 DSHOW / MSMF。")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            while not self.stopped.is_set():
                ok, frame = cap.read()
                timestamp = time.perf_counter()
                if not ok:
                    raise RuntimeError("摄像头取帧中断，请停止后重新启动。")
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait((timestamp, frame))
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()

    def read(self):
        while not self.stopped.is_set():
            try:
                return self.frames.get(timeout=0.1)
            except queue.Empty:
                if self.error:
                    raise RuntimeError(self.error)
        return None

    def stop(self):
        self.stopped.set()
