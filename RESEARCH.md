# 神经网络对照与训练研究

本项目接入 `open-rppg==0.1.1` 的预训练权重。界面为传统 / NN 两路选择，默认 POS + RhythmMamba.pure；传统可切换 CHROM，NN 可切换 TSCAN.pure、PhysNet.pure。当前运行后端为 Windows CPU / JAX，精度强制 float32：上游默认 mixed_float16 在本机 TSCAN 推理中产生了全 NaN，float32 已恢复正常输出。

## 安装和使用

先安装主程序，再运行：

```powershell
.\setup-neural.ps1
```

不执行 PowerShell 脚本时：

```powershell
py -3.11 -m venv .venv-neural
.\.venv-neural\Scripts\python.exe -m pip install -r requirements-neural.lock.txt
.\.venv-neural\Scripts\python.exe -m heartbeat.neural_service TSCAN.pure --check
```

通过安装生成的 `Video Heart Beat.lnk` 启动主程序，选择算法和模型后点“开始”。首次加载/编译可能较慢，界面会显示状态。模型加载完成后开始采集，共享采集起点。选择“关闭”可仅运行传统算法。环境错误显示在神经网络状态栏，详情见 `artifacts/neural.log`。

推理不上传视频；神经网络环境 `.venv-neural` 与界面/MediaPipe 环境 `.venv` 分开。权重随工具包安装。模型可在 CPU 上运行，但速度取决于模型和设备，不承诺每秒推理完成；同时只允许一个任务，不积压窗口。

## 对照协议

- 输入来自同一视频、同一选定人脸和同一时间窗口。
- CHROM/POS：额头几何掩膜的 RGB 均值；神经网络：人脸框扩大到 1.2 倍、裁到画面内，缩放至 RGB 128×128，库再缩放至各模型要求的尺寸。
- 模型按 30 FPS 的均匀时间轴取最近原始帧；保存取帧索引。传统信号按原处理流程对 RGB 线性重采样。
- 使用工具包公开 `process_faces_tensor` / `bvp(raw=True)` 接口，保留其内部必要的模型输出转换。随后三路共用本项目 0.7–3.5 Hz 滤波、频谱、峰能量占比与门限。
- CHROM 的色度组合内部也需要带通滤波，统一采用 0.7–3.5 Hz；该设置与 rPPG-Toolbox 示例的 0.7–2.5 Hz 不同。
- 摄像头运动、采样和额头有效像素的公共质量门限也会抑制 NN 显示。模型原生心率仍单独记录，以便研究公共门限/后处理的影响。
- 网络结果返回时，界面显示**对应窗口**的已选传统算法和 NN 结果。两条曲线保持同窗；采集状态仍继续更新。研究导出包含 CHROM、POS、NN 三种结果。
- 丢脸、长间断和重选时递增 segment_id、清空显示；旧任务结果不会显示到新目标上。已完成的历史研究窗口仍保留其 segment_id。

当前是系统对照：ROI、模型训练数据和时间预处理有差异，不能把全部差异归因于网络架构。open-rppg 是第三方移植实现，此接入不等同于论文官方实现的严格复现。

## 导出

选择“导出 CSV…”后：

- 原 CSV：逐帧额头 RGB、运动和有效像素比例，以及传统算法实时结果。
- 同名 `.comparison.csv`：每个已完成神经网络窗口的三路结果、NN 原生结果、峰能量占比和推理耗时。对照时使用这个文件，避免混用不同时间窗口。

勾选“保存研究样本”后，每次会话会在 `research-data/<会话>/` 保存窗口 NPZ 和 JSON。会保存人脸图像，使用后可自行管理存储。

| 字段 | 内容 |
| --- | --- |
| `faces` | 原采样时间轴上的 RGB uint8 人脸裁剪，T×128×128×3 |
| `timestamps` | 对应原采样时间戳，秒 |
| `face_boxes` | 归一化人脸框 x1,y1,x2,y2 |
| `rgb_samples` | 列：时间、额头 R/G/B、每帧归一化位移、有效像素比例 |
| `raw_bvp`, `bvp_timestamps` | 工具包输出的未做本项目公共滤波的 BVP 与时间戳 |
| `source_frame_indices` | 模型均匀时间轴对应的原始帧索引 |
| `chrom_wave`, `pos_wave`, `nn_wave` | 供展示的标准化波形 |

JSON 记录模型名、工具包版本、权重 SHA-256、float32 精度、输入尺寸、源视频 SHA-256、segment_id、时间范围、质量原因和估计结果。摄像头输入记录设备与后端，不包含原始整幅视频。

当前研究样本 schema 为 2，传统对照为 CHROM/POS，波形字段为 `chrom_wave`。此前 schema 1 的样本使用 GREEN/POS 和 `green_wave`；历史文件保留原算法含义。

读取样本：

```python
import json
import numpy as np

metadata = json.load(open('window-00000.json', encoding='utf-8'))
with np.load('window-00000.npz', allow_pickle=False) as sample:
    frames = sample['faces']
    times = sample['timestamps']
    teacher_bvp = sample['raw_bvp']
```

## 用于训练研究

这些导出数据是输入和模型预测，**没有同步参考 PPG 标签**。JSON 明确标记 `has_reference_ppg: false`。可以用于分析失败、设计区域权重、研究自监督目标或教师蒸馏；将预测用作伪标签时需明确教师来源。

验证训练改进需要另行获得同步参考信号。划分训练/验证/测试时按被试或独立会话分组：同一录像的相邻重叠窗口不能随机拆到不同集合。比较时同时报告误差、有效输出率和耗时，训练来源为 PURE 的权重在 PURE 上测试需核对原始训练划分。

## 来源与许可

- [open-rppg](https://github.com/KegangWangCCNU/open-rppg)：工具代码 MIT，预训练权重需按原作者许可单独核对。
- [TSCAN / MTTS-CAN](https://github.com/xliucs/MTTS-CAN)
- [RhythmMamba](https://github.com/zizheng-guo/RhythmMamba)
- [PhysNet](https://github.com/ZitongYu/PhysNet)

修改和公开发布时保留上游署名，并在实验中注明采用 open-rppg 移植版及实际权重指纹。
