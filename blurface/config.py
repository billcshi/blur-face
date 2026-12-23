"""Typed application configuration and validation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path


class ConfigError(ValueError):
    """Raised when a user supplied configuration is unsafe or invalid."""


IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)
BLUR_REFERENCE_SHORT_EDGE = 1080


@dataclass(frozen=True, slots=True)
class AppConfig:
    input: Path
    output: Path = Path("output_blur.mp4")
    overwrite: bool = False
    detector: str = "yunet"
    model: str = "face_detection_yunet_2023mar.onnx"
    threshold: float = 0.3
    time_thresholds: tuple[tuple[float, float], ...] = ()
    detect_max_side: int = 960
    detect_stride: int = 1
    mask_scale: float = 1.5
    mask_shape: str = "rounded-rect"
    mask_engine: str = "geometric"
    sam_mask_expansion: float = 0.12
    segmentation_combine: str = "union"
    sam2_model: str = "facebook/sam2.1-hiera-small"
    sam2_refresh_interval: int = 15
    face_parsing_model: str = "jonathandinu/face-parsing"
    temporal_stabilization: bool | None = None
    backfill_frames: int = 10
    release_hold_frames: int = 5
    scene_cut_sensitivity: float = 0.55
    temporal_storage_limit_mb: int = 4096
    blur_strategy: str = "adaptive"
    blur_kernel: int = 251
    blur_kernel_min: int = 101
    device: str = "auto"
    ffmpeg: Path | None = None
    job_temp_dir: Path | None = None
    debug: bool = False
    mask_preview: bool = False
    profile: bool = False
    lost_buffer: int = 15
    smooth: float = 0.7
    min_face_size: int = 30
    max_face_height_ratio: float = 1.0
    use_nvenc: bool = True
    offline: bool = False

    @property
    def use_temporal_stabilization(self) -> bool:
        """Default off (ultra-fast single-pass) for geometric; on for contour engines."""
        if self.temporal_stabilization is not None:
            return bool(self.temporal_stabilization)
        return self.mask_engine in {"sam2.1", "face-parsing", "mediapipe"}

    def validate(self) -> AppConfig:
        if not self.input:
            raise ConfigError("input path is required")
        expanded_output = self.output.expanduser()
        if self.input.expanduser().resolve() == expanded_output.resolve():
            raise ConfigError("input and output must be different files")
        if expanded_output.is_dir():
            raise ConfigError(f"output path is a directory, not a file: {self.output}")
        if os.path.lexists(expanded_output) and not self.overwrite:
            raise ConfigError("output already exists; use --overwrite to replace it")
        if not self.model.strip():
            raise ConfigError("--model cannot be empty")
        if self.detector not in {"yunet", "yolo", "scrfd"}:
            raise ConfigError("--detector must be yunet, yolo, or scrfd")
        model_suffix = Path(self.model).suffix.lower()
        if self.detector in {"yunet", "scrfd"} and model_suffix != ".onnx":
            raise ConfigError(f"--detector {self.detector} requires an ONNX --model")
        if self.detector == "yolo" and model_suffix != ".pt":
            raise ConfigError("--detector yolo requires a .pt --model")
        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ConfigError("--thresh must be between 0 and 1")
        for second, threshold in self.time_thresholds:
            if not math.isfinite(second) or second < 0:
                raise ConfigError("--time-thresh seconds must be finite and non-negative")
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ConfigError("--time-thresh values must be between 0 and 1")
        if self.detect_max_side < 0 or (0 < self.detect_max_side < 160):
            raise ConfigError("--detect-max-side must be 0 or at least 160")
        if self.detect_stride < 1 or self.detect_stride > 15:
            raise ConfigError("--detect-stride must be between 1 and 15")
        if not math.isfinite(self.mask_scale) or self.mask_scale < 1.0:
            raise ConfigError("--mask-scale must be finite and at least 1")
        if self.mask_shape not in {"rounded-rect", "rectangle", "ellipse"}:
            raise ConfigError(
                "--mask-shape must be rounded-rect, rectangle, or ellipse"
            )
        if self.mask_engine not in {
            "geometric",
            "sam2.1",
            "face-parsing",
            "mediapipe",
        }:
            raise ConfigError(
                "--mask-engine must be geometric, sam2.1, face-parsing, or mediapipe"
            )
        if self.mask_engine == "sam2.1" and not self.sam2_model.strip():
            raise ConfigError("--sam2-model is required by --mask-engine sam2.1")
        if (
            self.mask_engine == "face-parsing"
            and not self.face_parsing_model.strip()
        ):
            raise ConfigError(
                "--face-parsing-model is required by --mask-engine face-parsing"
            )
        if self.sam2_refresh_interval <= 0:
            raise ConfigError("--sam2-refresh-interval must be positive")
        if not 0 <= self.backfill_frames <= 60:
            raise ConfigError("--backfill-frames must be between 0 and 60")
        if not 0 <= self.release_hold_frames <= 30:
            raise ConfigError("--release-hold-frames must be between 0 and 30")
        if not math.isfinite(self.scene_cut_sensitivity) or not 0.0 <= self.scene_cut_sensitivity <= 1.0:
            raise ConfigError(
                "--scene-cut-sensitivity must be between 0 and 1"
            )
        if self.temporal_storage_limit_mb < 64:
            raise ConfigError(
                "--temporal-storage-limit-mb must be at least 64"
            )
        if not math.isfinite(self.sam_mask_expansion) or not 0.0 <= self.sam_mask_expansion <= 0.5:
            raise ConfigError("--sam-mask-expansion must be between 0 and 0.5")
        if self.segmentation_combine not in {
            "union",
            "intersection",
            "mask-only",
        }:
            raise ConfigError(
                "--segmentation-combine must be union, intersection, or mask-only"
            )
        if self.blur_kernel <= 0:
            raise ConfigError("--blur-kernel must be positive")
        if self.blur_kernel_min <= 0:
            raise ConfigError("--blur-kernel-min must be positive")
        if (
            self.blur_strategy == "adaptive"
            and self.blur_kernel_min > self.blur_kernel
        ):
            raise ConfigError("--blur-kernel-min cannot exceed --blur-kernel")
        if self.blur_strategy not in {"adaptive", "fixed"}:
            raise ConfigError("--blur-strategy must be adaptive or fixed")
        valid_device = self.device in {"auto", "cpu", "cuda", "mps"}
        if not valid_device and self.device.startswith("cuda:"):
            suffix = self.device.split(":", 1)[1]
            valid_device = suffix.isdigit()
        if not valid_device:
            raise ConfigError("--device must be auto, cpu, cuda, cuda:N, or mps")
        if self.ffmpeg is not None and not self.ffmpeg.expanduser().is_file():
            raise ConfigError(f"--ffmpeg executable does not exist: {self.ffmpeg}")
        if self.job_temp_dir is not None and not self.job_temp_dir.expanduser().is_dir():
            raise ConfigError(
                f"--job-temp-dir does not exist: {self.job_temp_dir}"
            )
        if self.debug and self.mask_preview:
            raise ConfigError("--debug and --mask-preview cannot be used together")
        if self.lost_buffer < 0:
            raise ConfigError("--lost-buffer cannot be negative")
        if not 0.0 <= self.smooth <= 1.0:
            raise ConfigError("--smooth must be between 0 and 1")
        if self.min_face_size < 1:
            raise ConfigError("--min-face-size must be at least 1")
        if not 0.0 < self.max_face_height_ratio <= 1.0:
            raise ConfigError("--max-face-height-ratio must be in (0, 1]")
        return self

    def blur_kernel_for(self, confidence: float, threshold: float) -> int:
        """Map detector confidence to an odd kernel within the configured range."""
        if self.blur_strategy == "fixed":
            return self._odd_kernel(self.blur_kernel)
        saturation = max(threshold, 0.85)
        if threshold >= saturation:
            ratio = 1.0
        else:
            ratio = (confidence - threshold) / (saturation - threshold)
            ratio = max(0.0, min(1.0, ratio))
        value = round(
            self.blur_kernel_min
            + ratio * (self.blur_kernel - self.blur_kernel_min)
        )
        return self._odd_kernel(value)

    def blur_kernel_for_frame(
        self,
        confidence: float,
        threshold: float,
        frame_shape: tuple[int, int],
    ) -> int:
        """Scale the shared 1080p blur strength for high-resolution media."""
        if len(frame_shape) != 2:
            raise ConfigError("frame shape must contain height and width")
        height, width = (int(value) for value in frame_shape)
        if height <= 0 or width <= 0:
            raise ConfigError("frame dimensions must be positive")
        base_kernel = self.blur_kernel_for(confidence, threshold)
        resolution_scale = max(
            1.0, min(height, width) / BLUR_REFERENCE_SHORT_EDGE
        )
        return self._odd_kernel(round(base_kernel * resolution_scale))

    @staticmethod
    def _odd_kernel(value: int) -> int:
        return value if value % 2 else value + 1

    def threshold_for(self, frame_index: int, fps: float) -> float:
        threshold = self.threshold
        if not self.time_thresholds:
            return threshold
        if fps <= 0:
            raise ConfigError("video FPS must be positive when --time-thresh is used")
        second = frame_index / fps
        for start, candidate in self.time_thresholds:
            if second >= start:
                threshold = candidate
            else:
                break
        return threshold


@dataclass(frozen=True, slots=True)
class ImageBatchConfig:
    """Validated still-image sources and their deterministic destinations."""

    options: AppConfig
    inputs: tuple[Path, ...]
    outputs: tuple[Path, ...]
    output_directory: Path

    def validate(self) -> ImageBatchConfig:
        if not self.inputs or len(self.inputs) != len(self.outputs):
            raise ConfigError("image batch inputs and outputs must be non-empty pairs")
        self.options.validate()
        output_keys: set[str] = set()
        for source, output in zip(self.inputs, self.outputs):
            if not source.expanduser().is_file():
                raise ConfigError(f"input image does not exist: {source}")
            if source.suffix.lower() not in IMAGE_SUFFIXES:
                raise ConfigError(f"unsupported input image format: {source}")
            if output.suffix.lower() not in IMAGE_SUFFIXES:
                raise ConfigError(f"unsupported output image format: {output}")
            if source.expanduser().resolve() == output.expanduser().resolve():
                raise ConfigError(f"input and output must be different files: {source}")
            key = os.path.normcase(str(output.expanduser().resolve())).casefold()
            if key in output_keys:
                raise ConfigError(f"multiple inputs map to the same output: {output}")
            output_keys.add(key)
            if os.path.lexists(output.expanduser()) and not self.options.overwrite:
                raise ConfigError(
                    f"output already exists; use --overwrite to replace it: {output}"
                )
        if os.path.lexists(self.output_directory.expanduser()) and not (
            self.output_directory.expanduser().is_dir()
        ):
            raise ConfigError(
                f"image batch output directory is not a directory: "
                f"{self.output_directory}"
            )
        if self.options.time_thresholds:
            raise ConfigError("--time-thresh is available only for video input")
        return self
