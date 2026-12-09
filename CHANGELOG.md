# Changelog

## 0.1.0 — 2026-12-09

- Windows camera and recorded-video input with selectable named cameras and refresh.
- Explicit DSHOW/MSMF device enumeration and re-resolution after device reordering.
- Two-panel traditional/neural comparison: POS and RhythmMamba.pure by default.
- Traditional method selection: POS or CHROM. Optional neural selection: TSCAN,
  RhythmMamba or PhysNet, in an isolated CPU/float32 environment.
- Forehead geometry, face selection, waveform and spectrum preview, shared-window
  comparisons, acquisition-quality gates and CSV export.
- Optional research windows containing face crops, RGB traces, predictions,
  preprocessing metadata and source/checkpoint hashes.
- Automated signal, selection, archive and device-mapping tests.

This is an experimental tool release. No systematic synchronized-reference accuracy
benchmark has been completed. Windows/Python 3.11 has been exercised locally;
Linux, clinical use and real-time GPU inference have not been validated.
