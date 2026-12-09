import cv2
import pytest

from heartbeat.camera import CameraDevice, camera_labels, resolve_camera


def test_camera_is_resolved_by_path_after_order_changes(monkeypatch):
    selected = CameraDevice('USB Camera', 0, cv2.CAP_DSHOW, 'device-a')
    reordered = CameraDevice('USB Camera', 1, cv2.CAP_DSHOW, 'device-a')
    other = CameraDevice('USB Camera', 0, cv2.CAP_DSHOW, 'device-b')
    monkeypatch.setattr('heartbeat.camera.list_cameras', lambda backend: [other, reordered])
    assert resolve_camera(selected) == reordered
    assert len(set(camera_labels([other, reordered]))) == 2


def test_disconnected_camera_is_not_replaced_by_same_index(monkeypatch):
    selected = CameraDevice('Original', 0, cv2.CAP_DSHOW, 'device-a')
    monkeypatch.setattr('heartbeat.camera.list_cameras', lambda backend: [CameraDevice('Other', 0, cv2.CAP_DSHOW, 'device-b')])
    with pytest.raises(RuntimeError):
        resolve_camera(selected)


def test_resolve_respects_camera_backend(monkeypatch):
    selected = CameraDevice('USB Camera', 2, cv2.CAP_MSMF, 'device-a')
    calls = []
    def enumerate_backend(backend):
        calls.append(backend)
        return [selected]
    monkeypatch.setattr('heartbeat.camera.list_cameras', enumerate_backend)
    assert resolve_camera(selected) == selected
    assert calls == ['MSMF']
