# RPPG Workbench

一个用于传统算法与预训练神经网络对照的摄像头 rPPG 实验工具。本地桌面程序名为 Video Heart Beat。

使用 PC 摄像头或录像，通过 **传统算法 / 神经网络两路界面**比较 rPPG。传统算法可选 POS、CHROM，神经网络可选 RhythmMamba、TSCAN、PhysNet；默认 **POS + RhythmMamba.pure**。提供中文界面、人脸点选、额头轮廓、脉搏波形、频谱、质量状态和 CSV 导出。

## 界面示例

![POS 与 RhythmMamba 对照界面；测试者下半张脸已遮挡](docs/images/comparison-redacted.png)

截图由项目作者提供并授权用于本项目文档。鼻子及下半张脸在测试完成后作不透明遮挡；遮挡仅用于公开截图，不是算法输入的一部分。界面中的 BPM、波形与质量状态是该窗口的算法输出，不是真实心率标签，也不用于判断人物健康状况。两种方法在此截图中的结果存在差异，本图仅演示界面，不构成精度验证或效果保证。原始截图、录像和人脸样本不随仓库发布。

## 项目目的

- **方法对照**：让 POS、CHROM 与预训练神经网络在同一录像、同一目标人脸和对应时间窗口上运行，比较心率、波形、频谱和有效输出情况。
- **失败分析**：展示实际额头区域与信号质量，观察运动、光照、遮挡、掉帧和相机处理对结果的影响。
- **训练研究**：记录输入、预测结果与处理参数，为后续研究区域权重、干扰抑制、自监督学习和蒸馏提供可复查的样本。

## 当前现状：v0.1.0 实验版

| 能力 | 当前状态 |
| --- | --- |
| 桌面与采集 | Windows / Python 3.11 已验证；支持按名称选择摄像头、刷新设备和视频回放 |
| 传统方法 | POS、CHROM；默认 POS |
| 神经网络 | open-rppg 移植版预训练 TSCAN、RhythmMamba、PhysNet；默认 RhythmMamba.pure，CPU / float32 |
| 对照与导出 | 两路界面、对应时间窗口、波形/频谱、质量门限、CSV 与可选研究样本 |
| 测试 | 28 项自动测试、干净安装和本机摄像头/录像链路验证通过 |
| 精度评测 | 尚未完成同步 PPG/ECG 参考信号的系统评测 |
| 训练流程 | 当前提供推理与样本导出，训练脚本待后续研究开发 |

目前的结果用于算法实验。稳定读数、方法间一致或较高质量分数都不等于已证明准确。Linux、实时 GPU 推理及临床用途尚未验证。神经网络使用既有权重，未在本项目中重新训练；模型输出不能作为真实 PPG 标签。

详细对照协议与研究样本格式见 [RESEARCH.md](RESEARCH.md)，验证范围见 [VALIDATION.md](VALIDATION.md)。

## 安装与启动

准备 Windows、64 位 Python 3.11 和 Git。完整安装默认的 POS + RhythmMamba 对照版本：

```powershell
git clone https://github.com/shawnyang13/rppg-workbench.git
cd rppg-workbench
.\setup-windows.ps1
.\setup-neural.ps1
.\run-windows.ps1
```

安装完成后可双击 `Video Heart Beat.lnk` 快捷方式启动，不依赖 `.cmd` 文件关联。也可双击 `run-windows.cmd`。

`setup-windows.ps1` 安装主程序并创建快捷方式；`setup-neural.ps1` 安装独立神经网络环境。只使用传统算法时，可以跳过后者，并在界面中把神经网络列表设为“关闭”。首次安装需要联网下载依赖与模型，首次神经网络加载/编译可能较慢。

安装脚本优先使用 `requirements-windows.lock.txt` 中已验证的依赖版本。

如果 PowerShell 阻止脚本，可直接运行以下命令，无需改变系统执行策略：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m heartbeat.model
py -3.11 -m venv .venv-neural
.\.venv-neural\Scripts\python.exe -m pip install -r requirements-neural.lock.txt
.\.venv\Scripts\python.exe -m heartbeat
```

首次安装会从 Google 官方地址下载 Face Landmarker 模型到 `models/face_landmarker.task`。之后运行无需联网，视频和 RGB 数据均在本机处理。下载失败时可重试 `python -m heartbeat.model`，也可手动将官方模型放到上述位置。

## 使用

1. 从列表按实际名称选择摄像头，插拔设备后点“刷新设备”。默认 DSHOW 后端；打不开时尝试 MSMF。录像用“选择视频”。后端切换时重新枚举并按设备路径匹配，不复用另一后端的序号。
2. 选择传统算法（POS / CHROM）和神经网络模型；默认 POS + RhythmMamba.pure。选择在开始前生效。
3. 可先选择“导出 CSV…”保存本次 RGB 与估计结果，再点“开始”。程序不录制原始视频；“保存研究样本”默认关闭，勾选后会保存人脸裁剪。
4. 单人自动选定；多人点击画面中的人脸。黄色轮廓表示实际额头区域。头发遮挡时需要调整位置。
5. 保持正脸、额头无遮挡、均匀稳定光线，积累约 15 秒。传统分析每秒更新；网络按 CPU 实际处理速度返回，界面显示对应窗口截止时间。画面不做镜像。
6. 丢脸后清空窗口，保留目标位置匹配；可用“重选 / 重新采集”解除原目标，再点击选脸。跨人遮挡或交叉移动仍可能混淆，需要手动重选。
7. 点“停止”释放摄像头。视频到结尾自动停止，保留最后结果便于检查。

蓝色为当前选择的传统算法，橙色为当前选择的神经网络；图例和结果卡显示实际方法名称。质量栏是心率频带内主峰附近功率占比，**不代表准确率或医学置信度**。画面中的有效像素比例由亮度裁剪决定；额头区域是关键点几何掩膜，尚不包含头发语义分割。

DSHOW（DirectShow）和 MSMF（Microsoft Media Foundation）是 Windows 的摄像头采集接口。设备驱动通过不同接口可能提供不同的格式和延迟，正常工作时无需切换。

## 数据与导出

- 所选 CSV 保存逐帧额头 RGB、采样质量与传统方法结果；同名 `.comparison.csv` 保存对应窗口的传统/NN 对照及模型原生心率。
- 勾选“保存研究样本”后，`research-data/` 保存人脸裁剪、时间戳、RGB、预测波形、算法参数和源视频/权重指纹。
- 推理与导出在本机进行。仓库和源码发布包仅包含作者授权且已遮挡的演示截图，不包含原始私人录像、未遮挡截图、人脸样本或测试数据；安装依赖/模型时需要联网。
- 研究样本是输入与预测记录，不包含同步参考 PPG。训练改进的精度验证仍需另行采集或获得参考信号。

## 常见问题

- **没有摄像头或设备变动**：连接设备后点“刷新设备”；打不开时确认没有被其他程序占用，再尝试 MSMF。
- **神经网络无法加载**：先运行 `setup-neural.ps1`，查看界面提示及 `artifacts/neural.log`；可暂时关闭 NN 使用传统方法。
- **一直没有 BPM**：先等待完整窗口，再检查额头遮挡、亮度、运动和采样状态。质量不足时程序会抑制读数。
- **双击 CMD 打开了文本编辑器**：使用安装脚本生成的 `.lnk` 快捷方式，或直接运行 `.venv\Scripts\python.exe -m heartbeat`。

## 处理与验证

- Windows 摄像头请求 640×480、30 FPS；使用实际处理帧的单调时间戳。录像优先使用解码时间戳，缺失时按标称 FPS 回退。
- 同一份 RGB 数据先均匀重采样，CHROM 和 POS 使用相同观察窗口。CHROM 使用 1.6 秒局部窗口、色度投影、带通后标准差比值自适应组合和 Hann 重叠相加；POS 使用 1.6 秒局部窗口，沿时间轴计算标准差。
- 分析频带 0.7–3.5 Hz（42–210 BPM），15 秒观察窗、每秒更新；FFT 补零只用于频谱插值。
- 长于 0.5 秒的采样间断重置窗口；低采样率、过多掉帧、明显运动、过暗或过曝、频谱过散会抑制输出。门限为首版经验值，尚未用同步指夹数据标定。
- CSV 包含时间、额头 RGB、运动、有效像素比例、A/B BPM、峰功率占比和状态。无有效 ROI 的帧不写入，间断可由时间戳识别。

运行自动测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖已知频率的合成 RGB 信号、共同亮度扰动、不规则采样、间断重置、质量门限和选脸。真实心率精度需要同步参考设备验证，当前仅用于算法实验。

已在本机 Windows / Python 3.11 验证：28 项自动测试通过，DSHOW 摄像头取帧与线程释放通过，两种后端的设备名称枚举通过，历史录像的 Qt + MediaPipe + ROI + 神经网络 + CSV 完整回放通过。录像文件名未当作同步心率参考。

完整界面回放检查可运行 `python tools/smoke_windows.py 视频路径 --seconds 23`，会打开窗口并自动停止，在 `artifacts/` 保存界面预览和检查结果。

窗口中只显示选定的两路；研究导出仍保留 CHROM/POS 两种传统结果，便于离线复核。

## 发布与许可

项目自身代码采用 [MIT License](LICENSE)。算法论文、依赖和权重来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。神经网络输出属于预测值，不是同步参考 PPG。

这是 v0.1.0 实验工具，尚未完成同步参考信号的系统精度评测。Linux、临床用途和实时 GPU 推理未验证。

源码包的干净安装和运行验证记录见 [VALIDATION.md](VALIDATION.md)。

生成源码包：`python tools/build_release.py`。发布包按白名单包含应用源码、测试、工具和文档，包含作者授权且已遮挡的演示截图，不包含历史源码、环境、权重、人脸样本、录像、未遮挡截图或本机快捷方式。

参考：[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)、[POS 对照实现](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/unsupervised_methods/methods/POS_WANG.py)。
