"""All algorithms consume the same timestamped RGB samples (RGB, never BGR)."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import signal


@dataclass
class Estimate:
    bpm: float | None = None
    quality: float = 0.0  # fraction of in-band power near the dominant peak
    wave: np.ndarray = field(default_factory=lambda: np.empty(0))
    frequencies: np.ndarray = field(default_factory=lambda: np.empty(0))
    power: np.ndarray = field(default_factory=lambda: np.empty(0))
    reason: str = "采集中"
    window_end: float | None = None
    inference_ms: float | None = None
    native_bpm: float | None = None


def pos(rgb: np.ndarray, fs: float) -> np.ndarray:
    output = np.zeros(len(rgb))
    length = max(3, round(1.6 * fs))
    for end in range(length, len(rgb) + 1):
        window = rgb[end - length:end]
        normalized = window / np.maximum(window.mean(axis=0), 1e-8)
        projected = np.array([[0, 1, -1], [-2, 1, 1]]) @ normalized.T
        std = projected.std(axis=1)  # standard deviation over TIME
        if std[1] < 1e-10:
            continue
        pulse = projected[0] + std[0] / std[1] * projected[1]
        output[end - length:end] += pulse - pulse.mean()
    return output


def chrom(rgb: np.ndarray, fs: float) -> np.ndarray:
    """CHROM color projections, filtered adaptive mixing and Hann overlap-add.

    De Haan & Jeanne (2013). Uses our shared 0.7–3.5 Hz analysis band
    rather than the 0.7–2.5 Hz setting in the rPPG-Toolbox reference.
    """
    output = np.zeros(len(rgb))
    length = int(np.ceil(1.6 * fs))
    length += length % 2
    if fs <= 7 or length < 24 or len(rgb) < length:
        return output
    sos = signal.butter(3, [0.7, 3.5], fs=fs, btype="bandpass", output="sos")
    taper = signal.windows.hann(length)
    weights = np.zeros(len(rgb))
    starts = list(range(0, len(rgb) - length + 1, length // 2))
    if starts[-1] != len(rgb) - length:
        starts.append(len(rgb) - length)
    for start in starts:
        window = rgb[start:start + length]
        normalized = window / np.maximum(window.mean(axis=0), 1e-8) - 1
        x = 3 * normalized[:, 0] - 2 * normalized[:, 1]
        y = 1.5 * normalized[:, 0] + normalized[:, 1] - 1.5 * normalized[:, 2]
        x = signal.sosfiltfilt(sos, x)
        y = signal.sosfiltfilt(sos, y)
        if y.std() < 1e-10:
            continue
        pulse = x - x.std() / y.std() * y
        output[start:start + length] += pulse * taper
        weights[start:start + length] += taper
    # Normalize overlap weights, including the final partial-hop window.
    np.divide(output, weights, out=output, where=weights > 1e-8)
    return output


def estimate(rgb: np.ndarray, fs: float, method: str) -> Estimate:
    algorithms = {"CHROM": chrom, "POS": pos}
    if method not in algorithms:
        raise ValueError(f"Unknown rPPG method: {method}")
    raw = algorithms[method](rgb, fs)
    return estimate_wave(raw, fs)


def estimate_wave(raw: np.ndarray, fs: float) -> Estimate:
    """Identical downstream filtering/PSD/gate for traditional and neural BVP."""
    raw = np.asarray(raw, dtype=float)
    if len(raw) < 30 or fs <= 7 or not np.isfinite(raw).all():
        return Estimate(reason="波形长度或采样率无效")
    raw = signal.detrend(raw)
    if not np.isfinite(raw).all() or np.std(raw) < 1e-8:
        return Estimate(reason="颜色变化不足")
    sos = signal.butter(3, [0.7, 3.5], fs=fs, btype="bandpass", output="sos")
    wave = signal.sosfiltfilt(sos, raw)
    # Keep the full 15-second observation aperture. Zero padding interpolates
    # the spectrum; it does not improve the physical frequency resolution.
    f, p = signal.periodogram(wave, fs, window="hann", nfft=max(4096, len(wave)))
    band = (f >= 0.7) & (f <= 3.5)
    f, p = f[band], p[band]
    peak = int(np.argmax(p))
    quality = float(p[np.abs(f - f[peak]) <= 0.12].sum() / max(p.sum(), 1e-20))
    bpm = float(f[peak] * 60)
    valid = quality >= 0.45
    return Estimate(bpm if valid else None, quality, wave / max(wave.std(), 1e-10),
                    f * 60, p / max(p.max(), 1e-20), "有效" if valid else "频谱不集中")


class PulseBuffer:
    def __init__(self, seconds: float = 15.0):
        self.seconds = seconds
        self.samples = deque()
        self.last_analysis = -float("inf")

    def clear(self):
        self.samples.clear()
        self.last_analysis = -float("inf")

    @property
    def duration(self):
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) > 1 else 0.0

    def add(self, timestamp: float, rgb, motion=0.0, usable=1.0):
        if self.samples and (timestamp <= self.samples[-1][0] or timestamp - self.samples[-1][0] > 0.5):
            self.clear()
        self.samples.append((timestamp, *rgb, motion, usable))
        while self.samples and timestamp - self.samples[0][0] > self.seconds + 0.1:
            self.samples.popleft()

    def analyse(self):
        if self.duration < self.seconds - 0.1:
            return None
        data = np.asarray(self.samples)
        if data[-1, 0] - self.last_analysis < 1.0:
            return None
        self.last_analysis = data[-1, 0]
        reason = self.quality_reason()
        if reason:
            return {name: Estimate(reason=reason) for name in ("CHROM", "POS")}
        dt = np.diff(data[:, 0])
        fs = 1 / np.median(dt)
        grid = np.arange(data[0, 0], data[-1, 0], 1 / fs)
        rgb = np.column_stack([np.interp(grid, data[:, 0], data[:, ch]) for ch in (1, 2, 3)])
        results = {name: estimate(rgb, fs, name) for name in ("CHROM", "POS")}
        for result in results.values():
            result.window_end = float(data[-1, 0])
        return results

    def quality_reason(self):
        data = np.asarray(self.samples)
        if len(data) < 2:
            return "采集中"
        dt = np.diff(data[:, 0])
        fs = 1 / np.median(dt)
        reason = None
        if fs < 15 or np.mean(dt > 1.8 / fs) > 0.1:
            reason = "帧率不足或掉帧过多"
        elif np.percentile(data[:, 4], 90) > 0.025:
            reason = "头部运动较大"
        elif data[:, 5].mean() < 0.75:
            reason = "额头过暗、过曝或有效面积不足"
        return reason
