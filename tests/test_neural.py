import numpy as np

from heartbeat.neural import FaceBuffer, crop_face, NeuralRunner
from heartbeat.signal import estimate_wave


def test_crop_is_clean_rgb_and_clamps_bounds():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:] = [20, 40, 180]
    crop = crop_face(frame, np.array([-0.1, -0.2, 1.1, 1.2]))
    assert crop.shape == (128, 128, 3)
    np.testing.assert_array_equal(crop[0, 0], [180, 40, 20])


def test_face_and_rgb_windows_share_timestamp_boundary():
    buffer = FaceBuffer()
    crop = np.zeros((2, 2, 3), np.uint8)
    for timestamp in np.arange(500) / 30:
        buffer.add(timestamp, crop, np.array([0, 0, 1, 1]))
    ts, faces, boxes = buffer.snapshot(2.0)
    assert ts[0] == 2.0
    assert len(ts) == len(faces) == len(boxes)
    buffer.add(20.0, crop, np.array([0, 0, 1, 1]))
    assert len(buffer.frames) == 1


def test_shared_bvp_estimator_recovers_network_wave_frequency():
    wave = np.sin(2 * np.pi * 1.5 * np.arange(450) / 30)
    assert abs(estimate_wave(wave, 30).bpm - 90) < 1
    assert estimate_wave(wave[:5], 30).bpm is None


def test_archive_contains_predictions_and_explicit_no_reference(tmp_path):
    from heartbeat.signal import Estimate
    runner = NeuralRunner('TSCAN.pure', tmp_path)
    try:
        values = {name: Estimate(bpm=70, wave=np.ones(4)) for name in ['CHROM', 'POS', 'NN']}
        response = {'metadata': {'model': 'TSCAN.pure'}, 'output': 'temporary-output.npz'}
        runner.save_archive(np.arange(4), np.zeros((4, 2, 2, 3), np.uint8), np.zeros((4, 4)),
                            np.zeros((4, 6)), np.ones(4), np.arange(4), np.arange(4), response, values, None)
        import json
        metadata = json.loads((tmp_path / 'window-00000.json').read_text(encoding='utf-8'))
        assert metadata['has_reference_ppg'] is False
        assert 'output' not in metadata
        with np.load(tmp_path / 'window-00000.npz', allow_pickle=False) as data:
            assert {'faces', 'timestamps', 'raw_bvp', 'rgb_samples', 'pos_wave'} <= set(data.files)
    finally:
        runner.cleanup()


def test_late_neural_result_cannot_replace_new_face_session():
    import queue
    from types import SimpleNamespace
    from heartbeat.worker import CaptureWorker

    class Sink:
        def __init__(self):
            self.values = []
        def emit(self, value):
            self.values.append(value)

    events = queue.SimpleQueue()
    events.put({'generation': 1, 'results': {'NN': 'old-person'}, 'status': 'old'})
    sink = Sink()
    fake = SimpleNamespace(neural=SimpleNamespace(events=events), estimates_ready=sink, neural_status=Sink())
    assert CaptureWorker.drain_neural(fake, generation=2) is None
    assert sink.values == []
