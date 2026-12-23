# Blur Face Local

**Offline face anonymization for video and images, with a local browser UI and CLI.**

[中文说明](README.zh.md) · [Version notes](CHANGELOG.md) ·
[Temporal design](docs/temporal-stabilization.md)

Blur Face decodes, analyzes, masks, and writes video or images on the local
computer. The browser page connects only to `127.0.0.1`; media is never uploaded.

## Masking modes & out-of-the-box presets

Most users never need to open **Advanced settings**: pick your video/images,
choose one of the four unified out-of-the-box presets (which bind the masking
engine, temporal stabilization, blur strength, and coverage together), and
click **Start processing**.

- **Fast geometric** (default): single-pass Kalman + ByteTrack two-stage
  tracking with scene-cut reset and adaptive multi-scale blur. Optionally
  enables lightweight offline bidirectional trajectory repair via
  `--temporal-stabilization` (or one checkbox in the UI).
- **Face Parsing (SegFormer GPU · recommended)** (`--mask-engine face-parsing`):
  runs a single batched GPU pass over cropped face ROIs (default
  `jonathandinu/face-parsing`) with offline bidirectional trajectory smoothing
  enabled by default—fast on NVIDIA GPUs while cleanly hugging facial contours.
- **SAM 2.1 high quality** (`--mask-engine sam2.1`): two-pass chunked GPU
  propagation (default `facebook/sam2.1-hiera-small`) with shared per-chunk
  video memory, automatic forward/reverse backfill, and box-guided smoothing.
- **MediaPipe Face Mesh (fast)** (`--mask-engine mediapipe`): zero-PyTorch
  468-point jawline contour masking with automatic fail-closed geometric
  fallback on extreme profiles or occlusions.

The default `face_detection_yunet_2023mar.onnx` detector comes from OpenCV Zoo
(MIT). **SCRFD ONNX** (`--detector scrfd`, default `scrfd_10g_bnkps.onnx`)
auto-downloads its SHA-256-verified weight on first use (unless `--offline` is
set) and runs on `onnxruntime` GPU/CPU when installed or OpenCV DNN CPU
otherwise. Optional **Ultralytics YOLO** (`--detector yolo`, AGPL-3.0 /
Enterprise; `akanametov/yolo-face` GPL-3.0 / Enterprise + WIDER FACE terms) is
never downloaded or enabled automatically. See `THIRD_PARTY_NOTICES.md` for all
model licenses and dataset terms.

## Still images and batches

Version 1.2.0 applies the same detection, geometric coverage, blur, preview, and
optional SAM policies to JPEG, PNG, WebP, BMP, and TIFF images. The CLI accepts
one image, multiple image paths, or one non-recursive image directory. Local
Studio has a bilingual **Video / Images** selector and native multi-image and
output-folder pickers. A batch loads the detector and optional SAM model once
and retains only the current image working set.

Each completed image is committed atomically. Without `--overwrite`, a file
that appears during processing is not replaced. Output images intentionally do
not copy EXIF or other source metadata, removing embedded location and camera
details as well. PNG, WebP, and TIFF transparency is preserved; choosing an
opaque output format for an alpha-bearing image fails without committing it.

## Quick start

Python 3.10 or newer and a system FFmpeg executable are required.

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

The setup output reports the duration of environment creation, dependency
installation, the small YuNet download, and the total. Geometric mode does not
install PyTorch. Setup rebuilds the isolated `.venv`, while preserving models
and user files, so dependencies removed by an upgrade cannot remain active.
On Windows, if FFmpeg is missing, `init.bat` discloses that Gyan's full build
is a large external GPL package and asks before invoking WinGet. Unix setup
only reports the system-package prerequisite.

During Windows initialization, setup explicitly asks whether to install the
optional YOLO detector and SAM 2.1 mask engine. Choosing **No** leaves the lean
MIT/Apache-default YuNet geometric runtime. CI skips both prompts. Either choice
can be made later by running:

```powershell
.\install-yolo.bat
.\install-sam2.bat
```

```bash
./install-yolo.sh
```

The optional YOLO installer asks for license acceptance, installs its PyTorch and
Ultralytics dependencies, and downloads the SHA-256-pinned
`yolov11m-face.pt`. Before acceptance it identifies the weight's upstream
GPL-3.0/Enterprise boundary and WIDER FACE training-data source. CI and
non-interactive initialization skip YOLO by default. See
`THIRD_PARTY_NOTICES.md` for exact upstream links.

On Linux/macOS, or to enable SAM later after declining the Windows prompt:

```powershell
.\install-sam2.bat
```

```bash
./install-sam2.sh
```

The SAM installer selects the tested CUDA runtime when NVIDIA is available and
otherwise installs the CPU runtime. A named SAM checkpoint may download during
model initialization, before analysis starts. Later jobs try the complete local
cache first, so they do not contact the Hub merely to check for updates. Use
offline mode to require cached files, or select a local model directory. Each
UI job is a separate process and therefore loads the weights once per job, while
an image batch reuses that one loaded model for every image.

Public Hugging Face checkpoints do not require an account. An optional
`.venv\Scripts\hf.exe auth login` on Windows (or `.venv/bin/hf auth login` on
Linux/macOS) removes the unauthenticated first-download notice and raises Hub
rate limits; credentials are handled by the Hugging Face client, not this app.

A normal `git pull` does not require reinitialization unless dependency lock
files or the setup scripts changed.

## Local Studio

![Blur Face Local Studio](docs/blur-face-local-studio.png)

The main form is designed to work out of the box without opening **Advanced
settings**: choose media type, input, output, a **Base detector** (`YuNet`,
`SCRFD (10G ONNX)`, or installed `YOLO`), and one of the enabled unified
presets:

- **Base detector**: `YuNet` (MIT built-in) enables the lightweight CPU presets
  (`Fast geometric` and `Face Mesh`); `SCRFD (10G ONNX)` auto-downloads its
  verified weight on first use and unlocks all 4 presets; installed `YOLO`
  (`yolov11m-face`, auto-selected when installed via `install-yolo`) unlocks
  `Fast geometric`, `GPU Smart`, and `SAM 2.1 High Quality`.
- **Fast geometric**: single-pass Kalman + ByteTrack tracking, no GPU or extra
  models needed — rounded rectangle, adaptive blur `101–251`, `1.5×` coverage.
- **Face Mesh (CPU fast)**: MediaPipe 468-point jawline contour (installed by
  default in `init.bat` / `init.sh`; set `BLUR_FACE_SKIP_MEDIAPIPE_INSTALL=1`
  to skip) + offline bidirectional backfill (`10` frames) and release hold (`5`
  frames), adaptive blur `101–251`, `union`, `0.12` expansion.
- **GPU Smart (recommended)**: SegFormer Face Parsing (`jonathandinu/face-parsing`,
  requires the shared PyTorch + Transformers runtime from `install-sam2.bat` /
  `./install-sam2.sh`) with batched GPU ROI inference + bidirectional backfill
  (`10` frames), adaptive blur `101–251`, `union`, `0.12` expansion.
- **SAM 2.1 High Quality**: heavy occlusion / 60fps footage — chunked GPU
  SAM 2.1 propagation (also installed by `install-sam2`) + strong adaptive blur
  `151–301`, `1.65×` coverage, `0.18` expansion, `15`-frame backfill, `8`-frame
  release hold.

**Advanced settings** remains available when you want to override the masking
engine manually, pick a different SAM 2.1 size (`Small` / `Tiny` / `Base+` /
`Large`), set a custom Face Parsing checkpoint, or fine-tune individual knobs.
The UI supports automatic English/Chinese selection and manual `Auto / EN / 中文`
switching.

Enable **Mask diagnostic video / 遮挡区域测试视频** to produce a black video
whose blue pixels are the exact final region that normal output would blur.
Source pixels, audio, boxes, IDs, and labels are excluded.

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

# Fast geometric + lightweight offline bidirectional trajectory
.venv/bin/blur-face input.mov -o output.mp4 --temporal-stabilization --overwrite

# SAM 2.1 (default hiera-small, chunked GPU propagation)
.venv/bin/blur-face input.mov -o output.mp4 --mask-engine sam2.1 --device cuda --overwrite

# Still images / batch
.venv/bin/blur-face portrait.jpg -o portrait_blurred.jpg
.venv/bin/blur-face photos/ -o blurred-images/
```

Useful defaults:

| Option | Default | Purpose |
|---|---:|---|
| `--detector` | `yunet` | `yunet`, optional `scrfd` (ONNX), or optional `yolo` |
| `--model` | `face_detection_yunet_2023mar.onnx` | Local detector weight (`.onnx` or `.pt`) |
| `--detect-max-side` | `960` | Adaptive max side for fast 1080p/4K detection (`0` = native) |
| `--detect-stride` | `1` | Run detector every N frames (`1`–`15`) |
| `--thresh` | `0.3` | Primary detector confidence threshold |
| `--mask-engine` | `geometric` | `geometric`, `face-parsing`, `sam2.1`, or `mediapipe` |
| `--mask-shape` | `rounded-rect` | Geometry and fallback shape |
| `--mask-scale` | `1.5` | Geometry and fallback expansion |
| `--segmentation-combine` | `union` | `union`, `intersection`, or `mask-only` |
| `--sam-mask-expansion` | `0.12` | Contour expansion fraction |
| `--sam2-model` | `facebook/sam2.1-hiera-small` | SAM 2.1 checkpoint or local directory |
| `--face-parsing-model` | `jonathandinu/face-parsing` | Face Parsing checkpoint or local directory |
| `--device` | `auto` | Compute device: `auto`, `cpu`, `cuda`, or `mps` |
| `--[no-]temporal-stabilization` | engine-aware | Off (single-pass) for `geometric`; on for contour engines |
| `--backfill-frames` | `10` | Same-scene reverse prediction window |
| `--release-hold-frames` | `5` | Forward release / smooth transition window |
| `--scene-cut-sensitivity` | `0.55` | Scene-cut reset sensitivity |
| `--lost-buffer` | `15` | Single-pass Kalman hold frames before dropping track |
| `--mask-preview` | off | Black/blue final-mask diagnostic video |

Run `blur-face --help` for all tracking, blur, encoding, and offline options.

## Privacy and output safety

- No automatic detector guarantees perfect recall; review sensitive output.
- Model initialization completes before the first frame is processed.
- Incomplete encoding never replaces the destination. Output is written to a
  job-owned partial path and atomically moved into place only after FFmpeg
  succeeds and produces a non-empty file.
- Image output follows the same no-partial-output rule per file. A failed or
  cancelled batch keeps completed images but never commits the current
  incomplete image.
- The UI owns a unique job directory on the destination filesystem (inside an
  image output folder). Normal exceptions, cancellation, and forced
  process-tree termination all trigger cleanup.
- FFmpeg is an external system prerequisite and is not bundled by this
  project. Its license depends on the build selected by the user.

## Development and CI

```bash
python -m unittest discover -s tests -v
python -m compileall -q blurface tests scripts
git diff --check
```

GitHub Actions runs unittest discovery and compile checks on Ubuntu and Windows
with Python 3.10 and 3.12. New `tests/test_*.py` files are included
automatically. CI explicitly provisions an external system FFmpeg before the
video integration tests. The default matrix remains model-free. Maintainers
can additionally set `BLUR_FACE_REAL_SAM2_MODEL` to a local checkpoint
directory when running unittest discovery to exercise the installed
Transformers processor/model/session contract on CPU.

## License

Project-owned source code is MIT © 2025 Jiechang Shi. Dependencies and model
assets keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
