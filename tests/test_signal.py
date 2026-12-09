import numpy as np
import pytest

from heartbeat.signal import PulseBuffer, estimate, pos, chrom, estimate_wave
from heartbeat.roi import FaceSelector


def synthetic(t, bpm=72):
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    light = 1 + 0.03 * np.sin(2 * np.pi * 0.2 * t)
    return np.column_stack((120 + 0.5 * pulse, 100 + 1.5 * pulse, 80 + 0.2 * pulse)) * light[:, None]


@pytest.mark.parametrize("bpm", [48, 72, 110, 150, 190])
@pytest.mark.parametrize("method", ["CHROM", "POS"])
def test_known_pulse(bpm, method):
    t = np.arange(450) / 30
    result = estimate(synthetic(t, bpm), 30, method)
    assert result.bpm is not None
    assert abs(result.bpm - bpm) < 2


def test_pos_rejects_common_mode_illumination():
    t = np.arange(450) / 30
    rgb = np.array([120, 100, 80]) * (1 + 0.05 * np.sin(2 * np.pi * 1.2 * t[:, None]))
    assert np.max(np.abs(pos(rgb, 30))) < 1e-8
    assert estimate(rgb, 30, "POS").bpm is None


def test_chrom_rejects_periodic_common_illumination():
    t = np.arange(451) / 30
    rgb = np.array([120, 100, 80]) * (1 + 0.08 * np.sin(2 * np.pi * 1.2 * t[:, None]))
    assert np.max(np.abs(chrom(rgb, 30))) < 1e-8
    assert estimate(rgb, 30, "CHROM").bpm is None


def test_chrom_recovers_pulse_under_stronger_in_band_light_interference():
    t = np.arange(451) / 30
    pulse = np.sin(2 * np.pi * 1.7 * t)
    light = 1 + 0.08 * np.sin(2 * np.pi * 1.2 * t)
    rgb = np.column_stack((120 + 0.5 * pulse, 100 + 1.5 * pulse, 80 + 0.2 * pulse)) * light[:, None]
    result = estimate(rgb, 30, "CHROM")
    assert result.bpm is not None and abs(result.bpm - 102) < 2
    assert abs(estimate_wave(rgb[:, 1], 30).bpm - 72) < 2


def test_unknown_algorithm_is_not_silently_treated_as_pos():
    with pytest.raises(ValueError):
        estimate(np.ones((450, 3)), 30, "typo")


def test_irregular_samples_and_gap_reset():
    rng = np.random.default_rng(4)
    t = np.cumsum(1 / 30 + rng.uniform(-0.003, 0.003, 500))
    buffer = PulseBuffer()
    result = None
    for timestamp, rgb in zip(t, synthetic(t)):
        buffer.add(timestamp, rgb)
        update = buffer.analyse()
        if update:
            result = update
    assert abs(result['POS'].bpm - 72) < 2
    buffer.add(t[-1] + 1, [120, 100, 80])
    assert buffer.duration == 0
    assert buffer.analyse() is None


@pytest.mark.parametrize("motion,usable", [(0.04, 1), (0, 0.4)])
def test_bad_acquisition_suppresses_bpm(motion, usable):
    buffer = PulseBuffer()
    t = np.arange(451) / 30
    for timestamp, rgb in zip(t, synthetic(t)):
        buffer.add(timestamp, rgb, motion, usable)
    assert all(result.bpm is None for result in buffer.analyse().values())


def test_empty_or_constant_signal_does_not_report_bpm():
    rgb = np.full((450, 3), 100.0)
    for method in ("POS", "CHROM"):
        assert estimate(rgb, 30, method).bpm is None


def test_face_selection_does_not_switch_to_other_person():
    selector = FaceSelector()
    a = np.array([0.1, 0.1, 0.4, 0.6])
    b = np.array([0.6, 0.1, 0.9, 0.6])
    assert selector.choose([a, b]) is None
    assert selector.choose([a, b], np.array([0.2, 0.3])) == 0
    assert selector.choose([b]) is None
    assert selector.choose([b, a]) == 1
