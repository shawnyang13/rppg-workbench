# Algorithms, dependencies and attribution

The root MIT license covers the application code written for Video Heart Beat.
It does not relicense third-party packages, pretrained weights, datasets or papers.
Dependencies are installed separately; this source release includes no third-party
model weights, dependency binaries, historical project sources or personal videos.

## Classical algorithms

The NumPy/SciPy implementations in `heartbeat/signal.py` implement the mathematical
CHROM and POS procedures, with this tool's windowing, band and quality policy.

- CHROM: Gerard de Haan and Vincent Jeanne, **Robust Pulse Rate From Chrominance-Based
  rPPG**, IEEE Transactions on Biomedical Engineering, 2013.
  [DOI](https://doi.org/10.1109/TBME.2013.2266196).
- POS: Wenjin Wang, Albertus C. den Brinker, Sander Stuijk and Gerard de Haan,
  **Algorithmic Principles of Remote PPG**, IEEE Transactions on Biomedical Engineering,
  2017. [DOI](https://doi.org/10.1109/TBME.2016.2609282).
- [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) was consulted for algorithm
  behavior. Its source files are not included in this release. Its
  [Responsible AI source code license](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/LICENSE)
  is distinct from this application's MIT license; do not assume its code is MIT.

## Neural inference

[open-rppg](https://github.com/KegangWangCCNU/open-rppg) provides the optional
inference implementation installed in a separate environment. Its tools/code use
MIT terms, while its notice explicitly assigns pretrained models/configurations
to their respective authors' terms. Installation of the upstream package includes
its weights. This source archive does not redistribute those weights or grant new
permissions over them. See the [upstream notice](https://github.com/KegangWangCCNU/open-rppg/blob/main/LICENSE).

Models used by the optional adapter:

- TSCAN / MTTS-CAN: Xin Liu, Josh Fromm, Shwetak Patel and Daniel McDuff,
  **Multi-Task Temporal Shift Attention Networks for On-Device Contactless Vitals
  Measurement**, NeurIPS 2020. [Project](https://github.com/xliucs/MTTS-CAN).
- RhythmMamba: Bochao Zou, Zizheng Guo, Xiaocheng Hu and Huimin Ma,
  **RhythmMamba: Fast, Lightweight, and Accurate Remote Physiological Measurement**,
  AAAI 2025. [Project](https://github.com/zizheng-guo/RhythmMamba).
- PhysNet: Zitong Yu, Xiaobai Li and Guoying Zhao, **Remote Photoplethysmograph Signal
  Measurement from Facial Videos Using Spatio-Temporal Networks**, BMVC 2019.
  [Project](https://github.com/ZitongYu/PhysNet).

Experiments should identify the open-rppg port and actual checkpoint hash, rather
than describe this adapter as an official-paper reproduction.

## Runtime dependencies and face model

NumPy, SciPy, OpenCV, MediaPipe, PySide6 Essentials/Qt, pyqtgraph,
cv2-enumerate-cameras, and the optional JAX/Keras inference stack retain their own
licenses and notices in the installed distributions. Qt/PySide has license terms
separate from this source project's MIT license; packaging those binaries requires
preserving their applicable notices and obligations.

The MediaPipe Face Landmarker model is downloaded from Google's official model
distribution on first use or setup. It is not included in the source release.
See [MediaPipe Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker).
