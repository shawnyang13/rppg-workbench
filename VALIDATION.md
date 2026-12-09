# v0.1.0 validation record

Date: 2026-12-09. Platform: Windows x64 / Python 3.11.

## Clean source installation

A source-only archive was extracted into a separate directory. Neither virtual
environment nor model files existed in that directory before setup.

- `setup-windows.ps1`: passed, including dependency installation, editable package
  installation, official Face Landmarker download and local shortcut generation.
- `setup-neural.ps1`: passed, including isolated dependencies and TSCAN.pure
  float32/CPU checkpoint initialization.
- Main-environment `pytest -q`: **28 passed**.
- `pip check`: passed in both isolated environments.
- Named-camera enumeration succeeded for DSHOW and MSMF on the development machine.

## Hardware and video checks

- Named USB-camera acquisition returned 640×480 frames; its reader thread stopped
  and released the device.
- Two-panel POS / RhythmMamba.pure replay completed with neural results from nine
  common windows and no reported worker errors.
- TSCAN.pure, RhythmMamba.pure and PhysNet.pure each produced finite 450-sample
  waveforms in local-video inference checks after forcing float32.
- Research archive fields and common-window comparison CSV were inspected.
- UI tests cover POS / RhythmMamba defaults, two visible result/curve slots,
  traditional method switching and named-camera selection.

The local videos and screenshots used for these checks are not included in the
source release. Video filenames were not treated as reference heart rates.

## Limits

No systematic synchronized PPG/ECG accuracy benchmark has been completed. This
record verifies execution and data flow, not medical accuracy or clinical fitness.
Linux, GPU inference, other camera drivers and other Windows machines have not
been validated. Complete clinical waveform or HRV fidelity has not been assessed.
