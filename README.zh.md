# Blur Face Local

**离线、本地优先的视频与图片人脸匿名化工具，提供本地网页 UI 和 CLI。**

[English](README.md) · [版本记录](CHANGELOG.md) ·
[时序设计](docs/temporal-stabilization.md)

Blur Face 在本机完成视频或图片的解码、分析、遮挡和写入。网页只连接
`127.0.0.1`，不会上传媒体内容。

## 遮挡模式与开箱即用预设

普通用户**无需展开高级参数**：在主界面选好输入/输出，直接点选 4 套一体化开箱即用预设（已将遮挡引擎、双向时序稳定、模糊强度与覆盖范围打包绑定），点击**开始处理**即可。

- **快速几何遮挡**（默认）：单遍卡尔曼 + ByteTrack 两阶段追踪，带切镜重置和自适应多级高速模糊；也支持一键开启轻量离线双向轨迹补全（`--temporal-stabilization`）。
- **人脸语义分割（SegFormer GPU · 推荐）**（`--mask-engine face-parsing`）：仅对人脸 ROI 做单次 GPU Batch 语义分割（默认 `jonathandinu/face-parsing`），默认开启离线双向轨迹稳定，NVIDIA 显卡上比 SAM 2.1 快一个数量级且紧贴面部轮廓、不吸背景。
- **SAM 2.1 高质量遮挡**（`--mask-engine sam2.1`）：两遍分块 GPU 传播（默认 `facebook/sam2.1-hiera-small`），每块共享一个视频 session、自动前向/反向补帧并做轨迹引导平滑，适合复杂遮挡与大角度侧脸。
- **MediaPipe 人脸网格（极速贴脸）**（`--mask-engine mediapipe`）：零 PyTorch 468 点脸型轮廓多边形，极端侧脸或重遮挡自动 fail-closed 回退几何遮罩。

默认检测器 `face_detection_yunet_2023mar.onnx` 来自 OpenCV Zoo（MIT 许可）；**SCRFD ONNX**（`--detector scrfd`，默认 `scrfd_10g_bnkps.onnx`）首次使用时自动下载并做 SHA-256 校验（开启 `--offline` 时禁用下载），安装 `onnxruntime`/`onnxruntime-gpu` 时优先走 ONNX Runtime 加速，否则回退 OpenCV DNN CPU；可选 **Ultralytics YOLO**（`--detector yolo`，AGPL-3.0 / Enterprise，`akanametov/yolo-face` 权重适用 GPL-3.0 / Enterprise 及 WIDER FACE 条款）不会自动下载或静默启用。完整许可与数据条款见 `THIRD_PARTY_NOTICES.md`。

## 静态图片与批处理

1.2.0 版将相同的检测、几何覆盖、模糊、预览和可选 SAM 策略用于 JPEG、
PNG、WebP、BMP 与 TIFF 图片。CLI 可接收单张图片、多张图片路径，或一个
非递归图片目录。本地工作台增加双语的“视频 / 图片”选择，以及原生的多图
和输出文件夹选择器。整批任务只加载一次检测器和可选 SAM 模型，内存中只
保留当前图片的工作数据。

每张完成的图片都会原子提交；未开启 `--overwrite` 时，处理中途新出现的
目标文件不会被替换。输出图片有意不复制 EXIF 等源文件元数据，也因此移除
其中可能包含的位置和相机信息。PNG、WebP 和 TIFF 的透明通道会保留；若为
带透明通道的图片选择无法保留透明度的输出格式，任务会失败且不会提交该文件。

## 快速开始

需要 Python 3.10 或更高版本，以及系统 FFmpeg。

### Windows

```powershell
git clone https://github.com/billcshi/blur-face.git
cd blur-face
.\init.bat
.\start-ui.bat
```

### Linux / macOS

```bash
git clone https://github.com/billcshi/blur-face.git
cd blur-face
chmod +x init.sh start-ui.sh
./init.sh
./start-ui.sh
```

初始化会分别显示创建环境、安装依赖、下载小型 YuNet 模型以及总耗时。
几何模式不安装 PyTorch。初始化会重建隔离的 `.venv`，但保留模型和用户
文件，从而避免升级后继续启用已删除的旧依赖。Windows 缺少 FFmpeg 时，
`init.bat` 会先说明 Gyan 完整版是体积较大的外部 GPL 软件，再询问是否通过
WinGet 安装；Unix 初始化只提示系统包依赖。

Windows 初始化会分别明确询问是否安装可选 YOLO 检测器和 SAM 2.1 mask
引擎。选择“否”后仍是精简的 MIT/Apache 默认 YuNet 几何环境；CI 会跳过
这两个提示。也可以稍后运行：

```powershell
.\install-yolo.bat
.\install-sam2.bat
```

```bash
./install-yolo.sh
```

可选安装器会再次要求确认上游许可，安装 PyTorch/Ultralytics，并下载经过
SHA-256 固定校验的 `yolov11m-face.pt`。确认前会明确显示该权重的上游
GPL-3.0/Enterprise 边界和 WIDER FACE 训练数据来源。CI 和非交互初始化
默认跳过 YOLO；准确的上游链接见 `THIRD_PARTY_NOTICES.md`。

Linux/macOS 初始化后，或 Windows 提示中选择跳过后，如需 SAM 可运行：

```powershell
.\install-sam2.bat
```

```bash
./install-sam2.sh
```

SAM 安装器在检测到 NVIDIA 时安装已测试的 CUDA 运行时，否则安装 CPU
运行时。命名的 SAM checkpoint 可以在模型初始化阶段、分析开始之前下载；
缓存后可启用离线模式，也可选择本地模型目录。

普通 `git pull` 不需要重新初始化，除非依赖 lock 文件或安装脚本发生变化。

## 本地工作台（开箱即用）

![Blur Face Local Studio](docs/blur-face-local-studio.png)

主界面专为**零调参开箱即用**设计：选好媒体类型、输入、输出，先选一个**检测基模**（`YuNet` / `SCRFD（10G ONNX）` / 已安装的 `YOLO`），再点选对应开放的开箱即用预设即可运行：

- **检测基模联动**：`YuNet`（MIT 内置）开放轻量 CPU 预设（**极速几何**、**极速贴脸**）；`SCRFD（10G ONNX）` 首次使用自动下载校验并解锁全部 4 套预设；已通过 `install-yolo` 安装的 `YOLO`（打开页面自动默认选中）开放 **极速几何**、**GPU 智能（推荐）**、**SAM 2.1 高精度**。
- **极速几何**：单遍卡尔曼 + ByteTrack 追踪，无需 GPU 或额外模型 — 圆角矩形、自适应模糊 `101–251`、`1.5×` 覆盖。
- **极速贴脸（MediaPipe）**：MediaPipe 468 点脸型轮廓（`init.bat` / `init.sh` 默认安装，可设 `BLUR_FACE_SKIP_MEDIAPIPE_INSTALL=1` 跳过）+ 双向轨迹向前补全 `10` 帧 / 消失保持 `5` 帧，自适应模糊 `101–251`、并集、`0.12` 轮廓膨胀。
- **GPU 智能（推荐）**：SegFormer 人脸语义分割（`jonathandinu/face-parsing`，与 SAM 2.1 共用 `install-sam2.bat` / `./install-sam2.sh` 安装的 PyTorch + Transformers 运行时）+ GPU ROI 批处理 + 双向轨迹补全 `10` 帧，自适应模糊 `101–251`、并集、`0.12` 膨胀。
- **SAM 2.1 高精度**：适合重度遮挡 / 60fps 手机视频 — 分块 GPU SAM 2.1 传播（同样由 `install-sam2` 安装）+ 强力自适应模糊 `151–301`、`1.65×` 覆盖、`0.18` 膨胀、向前补全 `15` 帧、消失保持 `8` 帧。

如需单独覆盖遮挡引擎、调整 SAM 2.1 尺寸（`Small` / `Tiny` / `Base+` / `Large`）或微调单项参数，可按需展开**展开高级参数**。UI 支持中英文自动识别与 `Auto / EN / 中文` 手动切换。

启用“**遮挡区域测试视频**”后，输出为黑色背景，蓝色像素就是正常结果最终会模糊的准确范围；其中不包含原视频像素、音频、检测框、Track ID 或文字。

## CLI

```powershell
.\.venv\Scripts\blur-face.exe input.mov -o output.mp4 --overwrite

.\.venv\Scripts\blur-face.exe input.mov -o output.mp4 `
  --mask-engine face-parsing `
  --detector scrfd `
  --model models\scrfd_10g_bnkps.onnx `
  --device cuda `
  --overwrite
```

```bash
.venv/bin/blur-face input.mov -o output.mp4 --overwrite

# 快速几何 + 轻量离线双向轨迹补全
.venv/bin/blur-face input.mov -o output.mp4 --temporal-stabilization --overwrite

# SAM 2.1（默认 hiera-small，分块 GPU 传播）
.venv/bin/blur-face input.mov -o output.mp4 --mask-engine sam2.1 --device cuda --overwrite

# 单张/批量图片
.venv/bin/blur-face portrait.jpg -o portrait_blurred.jpg
.venv/bin/blur-face photos/ -o blurred-images/
```

常用默认值：

| 参数 | 默认值 | 用途 |
|---|---:|---|
| `--detector` | `yunet` | `yunet`、可选 `scrfd`（ONNX）或可选 `yolo` |
| `--model` | `face_detection_yunet_2023mar.onnx` | 本地检测权重（`.onnx` 或 `.pt`） |
| `--detect-max-side` | `960` | 1080p/4K 检测自适应最大边长（`0` 为原分辨率） |
| `--detect-stride` | `1` | 检测步长（`1`–`15` 帧） |
| `--thresh` | `0.3` | 主检测置信度阈值 |
| `--mask-engine` | `geometric` | `geometric`、`face-parsing`、`sam2.1` 或 `mediapipe` |
| `--mask-shape` | `rounded-rect` | 几何与 fallback 形状 |
| `--mask-scale` | `1.5` | 几何与 fallback 扩张范围 |
| `--segmentation-combine` | `union` | `union`、`intersection` 或 `mask-only` |
| `--sam-mask-expansion` | `0.12` | 轮廓膨胀比例 |
| `--sam2-model` | `facebook/sam2.1-hiera-small` | SAM 2.1 模型 ID 或本地目录 |
| `--face-parsing-model` | `jonathandinu/face-parsing` | Face Parsing 模型 ID 或本地目录 |
| `--device` | `auto` | 计算设备：`auto`、`cpu`、`cuda` 或 `mps` |
| `--[no-]temporal-stabilization` | 按引擎自动 | 几何默认关（极速单遍）；轮廓引擎默认开 |
| `--backfill-frames` | `10` | 同镜头向前预测补帧窗口 |
| `--release-hold-frames` | `5` | 消失后过渡保持窗口 |
| `--scene-cut-sensitivity` | `0.55` | 镜头切换重置灵敏度 |
| `--lost-buffer` | `15` | 单遍卡尔曼丢失保持帧数 |
| `--mask-preview` | 关 | 黑/蓝最终 mask 测试视频 |

运行 `blur-face --help` 查看全部追踪、模糊、编码和离线参数。

SAM checkpoint 首次使用时可能在分析开始前下载；后续任务会先尝试完整的
本地缓存，不会仅为检查更新而访问 Hub。勾选离线模式可强制只用缓存，也可
选择本地模型目录。UI 的每个任务是独立进程，因此每个任务会加载一次权重；
同一个图片批次内则会复用这一个模型实例。

公开 Hugging Face checkpoint 无需账号。可选执行 Windows 的
`.venv\Scripts\hf.exe auth login`（Linux/macOS 为 `.venv/bin/hf auth login`），
可去除首次下载时的未认证提示并提高 Hub 限速；凭据由 Hugging Face 客户端
管理，本程序不会读取或保存 token。

## 隐私与输出安全

- 自动检测器无法保证 100% 召回；发布敏感视频或图片前必须检查结果。
- 所有模型初始化都在处理第一帧之前完成。
- 编码失败不会替换目标文件。只有 FFmpeg 成功退出且生成非空文件后，才会
  原子提交输出。
- 图片输出逐文件遵循相同的无残缺提交规则。批处理失败或取消时，已经完成的
  图片会保留，但当前未完成图片绝不会提交。
- UI 在目标文件系统创建唯一作业目录（图片任务位于输出文件夹内）；普通异常、
  取消以及强制终止进程树后都会清理其中的 mask、运动代理和 partial 输出。
- FFmpeg 是用户提供的外部系统工具，本项目不捆绑；其许可证取决于用户选择的
  FFmpeg 构建。

## 开发与 CI

```bash
python -m unittest discover -s tests -v
python -m compileall -q blurface tests scripts
git diff --check
```

GitHub Actions 在 Ubuntu 和 Windows 上使用 Python 3.10、3.12 运行 unittest
发现和编译检查；新增的 `tests/test_*.py` 会自动进入 CI。CI 会在视频集成
测试前显式准备外部系统 FFmpeg；默认矩阵不需要模型。维护者也可以在运行
unittest discovery 前，将
`BLUR_FACE_REAL_SAM2_MODEL` 指向本地 checkpoint 目录，以 CPU 实际验证
已安装 Transformers 的 processor/model/session 契约。

## 许可证

项目原创源码采用 MIT，© 2025 Jiechang Shi。依赖和模型资产保留各自许可证，
详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
