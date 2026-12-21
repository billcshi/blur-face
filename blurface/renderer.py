"""Fast multi-scale Gaussian blur, per-component mask rendering, and debug draw."""

from __future__ import annotations

import cv2
import numpy as np


def _has_opencv_cuda() -> bool:
    """Return True only when OpenCV has working CUDA support."""
    if not hasattr(cv2, "cuda") or not hasattr(cv2, "cuda_GpuMat"):
        return False
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except (AttributeError, cv2.error):
        return False


HAS_CUDA = _has_opencv_cuda()
_CUDA_FALLBACK_WARNED = False

PALETTE = [
    (255, 80, 80),
    (80, 255, 80),
    (80, 80, 255),
    (255, 255, 80),
    (255, 80, 255),
    (80, 255, 255),
    (255, 160, 40),
    (160, 40, 255),
    (40, 255, 160),
    (255, 120, 180),
    (120, 180, 255),
    (180, 255, 120),
]


def color_for(track_id: int):
    """Return a distinct BGR color for a given track ID."""
    return PALETTE[track_id % len(PALETTE)]


MASK_SHAPES = frozenset({"rounded-rect", "rectangle", "ellipse"})


def _prepare_region(frame: np.ndarray, bbox, kernel: int, mask_scale: float):
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image")
    if kernel <= 0:
        raise ValueError("blur kernel must be positive")
    kernel = kernel if kernel % 2 else kernel + 1
    if mask_scale < 1.0:
        raise ValueError("mask scale must be at least 1")
    values = np.asarray(bbox, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("bounding box must contain four finite coordinates")
    x1, x2 = sorted((values[0], values[2]))
    y1, y2 = sorted((values[1], values[3]))
    width, height = x2 - x1, y2 - y1
    frame_h, frame_w = frame.shape[:2]
    bx1 = max(0, int(np.floor(x1 - width * (mask_scale - 1) / 2)))
    by1 = max(0, int(np.floor(y1 - height * (mask_scale - 1) / 2)))
    bx2 = min(frame_w, int(np.ceil(x2 + width * (mask_scale - 1) / 2)))
    by2 = min(frame_h, int(np.ceil(y2 + height * (mask_scale - 1) / 2)))
    inner = (
        max(0, int(np.floor(x1)) - bx1),
        max(0, int(np.floor(y1)) - by1),
        min(bx2 - bx1, int(np.ceil(x2)) - bx1),
        min(by2 - by1, int(np.ceil(y2)) - by1),
    )
    return bx1, by1, bx2, by2, kernel, inner


def prepare_mask_region(
    frame: np.ndarray,
    bbox,
    mask_scale: float,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return the exact ROI geometry shared by mask generators and rendering."""
    bx1, by1, bx2, by2, _kernel, inner = _prepare_region(
        frame, bbox, 1, mask_scale
    )
    return (bx1, by1, bx2, by2), inner


def _coverage_mask(
    width: int,
    height: int,
    inner: tuple[int, int, int, int],
    shape: str,
) -> np.ndarray:
    """Build a mask while keeping the full inner detection rectangle covered."""
    if shape not in MASK_SHAPES:
        raise ValueError(f"mask shape must be one of: {', '.join(sorted(MASK_SHAPES))}")
    mask = np.zeros((height, width), dtype=np.uint8)
    if width <= 0 or height <= 0:
        return mask
    if shape == "rectangle":
        mask[:] = 255
        return mask
    if shape == "ellipse":
        cv2.ellipse(
            mask,
            (width // 2, height // 2),
            (width // 2, height // 2),
            0,
            0,
            360,
            255,
            -1,
        )
        return mask

    ix1, iy1, ix2, iy2 = inner
    radius = min(
        round(min(width, height) * 0.2),
        ix1,
        iy1,
        max(0, width - ix2),
        max(0, height - iy2),
    )
    if radius <= 0:
        mask[:] = 255
        return mask
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for center in (
        (radius, radius),
        (width - radius - 1, radius),
        (radius, height - radius - 1),
        (width - radius - 1, height - radius - 1),
    ):
        cv2.circle(mask, center, radius, 255, -1)
    if ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = 255
    return mask


def _custom_coverage_mask(
    coverage_mask: np.ndarray,
    width: int,
    height: int,
    inner: tuple[int, int, int, int],
    combine: str,
) -> np.ndarray:
    """Validate a custom mask and enforce the selected combination policy."""
    mask = np.asarray(coverage_mask)
    if mask.shape != (height, width):
        raise ValueError(
            "custom coverage mask must match the expanded render region"
        )
    if not np.all(np.isfinite(mask)):
        raise ValueError("custom coverage mask must contain finite values")
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if combine not in {"union", "intersection", "mask-only"}:
        raise ValueError(
            "segmentation combine must be union, intersection, or mask-only"
        )
    if combine == "union":
        ix1, iy1, ix2, iy2 = inner
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 255
    elif combine == "intersection":
        ix1, iy1, ix2, iy2 = inner
        core = np.zeros_like(mask)
        if ix2 > ix1 and iy2 > iy1:
            core[iy1:iy2, ix1:ix2] = 255
        mask = cv2.bitwise_and(mask, core)
    return mask


def _fast_gaussian_blur(roi: np.ndarray, kernel: int) -> np.ndarray:
    """Adaptive multi-scale Gaussian blur equivalent to large-kernel convolution.

    For large kernels (e.g., 101-501px), downscaling by an adaptive factor so
    the reduced kernel stays in [15, 31] cuts CPU work by 50x-300x while
    producing a perceptually indistinguishable heavy anonymization blur.
    """
    h, w = roi.shape[:2]
    if kernel >= 25 and min(w, h) >= 16:
        # Pick downscale factor keeping reduced kernel near ~21px and side >= 8px.
        max_scale = max(1, min(w, h) // 8)
        scale = min(16, max_scale, max(2, kernel // 19))
        if scale >= 2:
            small_w = max(1, w // scale)
            small_h = max(1, h // scale)
            small_k = max(3, int(round(kernel / scale)) | 1)
            small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
            small_blur = cv2.GaussianBlur(small, (small_k, small_k), 0)
            return cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(roi, (kernel, kernel), 0)


def apply_blur_cpu(
    frame: np.ndarray,
    bbox,
    kernel: int,
    mask_scale: float = 1.15,
    frame_w: int = 1920,
    frame_h: int = 1080,
    mask_shape: str = "rounded-rect",
    coverage_mask: np.ndarray | None = None,
    segmentation_combine: str = "union",
) -> None:
    """Apply fast Gaussian blur to a region of the frame (mutates in place)."""
    del frame_w, frame_h
    bx1, by1, bx2, by2, kernel, inner = _prepare_region(
        frame, bbox, kernel, mask_scale
    )
    roi = frame[by1:by2, bx1:bx2]
    if roi.size == 0:
        return
    h, w = roi.shape[:2]
    mask = (
        _coverage_mask(w, h, inner, mask_shape)
        if coverage_mask is None
        else _custom_coverage_mask(
            coverage_mask, w, h, inner, segmentation_combine
        )
    )
    blurred = _fast_gaussian_blur(roi, kernel)
    cv2.copyTo(blurred, mask, roi)


def apply_mask_preview(
    frame: np.ndarray,
    bbox,
    kernel: int,
    mask_scale: float = 1.15,
    frame_w: int = 1920,
    frame_h: int = 1080,
    mask_shape: str = "rounded-rect",
    coverage_mask: np.ndarray | None = None,
    segmentation_combine: str = "union",
) -> None:
    """Paint the exact render coverage blue on an already-black frame."""
    del kernel, frame_w, frame_h
    bx1, by1, bx2, by2, _kernel, inner = _prepare_region(
        frame, bbox, 1, mask_scale
    )
    roi = frame[by1:by2, bx1:bx2]
    if roi.size == 0:
        return
    height, width = roi.shape[:2]
    mask = (
        _coverage_mask(width, height, inner, mask_shape)
        if coverage_mask is None
        else _custom_coverage_mask(
            coverage_mask,
            width,
            height,
            inner,
            segmentation_combine,
        )
    )
    roi[mask == 255] = (255, 0, 0)


def apply_blur_gpu(
    frame: np.ndarray,
    bbox,
    kernel: int,
    mask_scale: float = 1.15,
    frame_w: int = 1920,
    frame_h: int = 1080,
    mask_shape: str = "rounded-rect",
    coverage_mask: np.ndarray | None = None,
    segmentation_combine: str = "union",
) -> None:
    """GPU-accelerated Gaussian blur via cv2.cuda (mutates in place)."""
    del frame_w, frame_h
    bx1, by1, bx2, by2, kernel, inner = _prepare_region(
        frame, bbox, kernel, mask_scale
    )
    roi = frame[by1:by2, bx1:bx2]
    if roi.size == 0:
        return
    h, w = roi.shape[:2]
    mask = (
        _coverage_mask(w, h, inner, mask_shape)
        if coverage_mask is None
        else _custom_coverage_mask(
            coverage_mask, w, h, inner, segmentation_combine
        )
    )
    gpu_roi = cv2.cuda_GpuMat()
    gpu_roi.upload(roi)
    if kernel >= 25 and min(w, h) >= 16:
        max_scale = max(1, min(w, h) // 8)
        scale = min(16, max_scale, max(2, kernel // 19))
        if scale >= 2:
            small_w, small_h = max(1, w // scale), max(1, h // scale)
            small_k = min(31, max(3, int(round(kernel / scale)) | 1))
            gpu_small = cv2.cuda.resize(gpu_roi, (small_w, small_h))
            gpu_filter = cv2.cuda.createGaussianFilter(
                gpu_small.type(), -1, (small_k, small_k), 0
            )
            gpu_blur_small = gpu_filter.apply(gpu_small)
            blurred = cv2.cuda.resize(gpu_blur_small, (w, h)).download()
            cv2.copyTo(blurred, mask, roi)
            return
    gpu_filter = cv2.cuda.createGaussianFilter(
        gpu_roi.type(), -1, (min(31, kernel), min(31, kernel)), 0
    )
    blurred = gpu_filter.apply(gpu_roi).download()
    cv2.copyTo(blurred, mask, roi)


def apply_blur(
    frame: np.ndarray,
    bbox,
    kernel: int,
    mask_scale: float = 1.15,
    frame_w: int = 1920,
    frame_h: int = 1080,
    mask_shape: str = "rounded-rect",
    coverage_mask: np.ndarray | None = None,
    segmentation_combine: str = "union",
) -> None:
    """Apply blur using GPU if available, falling back to CPU."""
    global HAS_CUDA, _CUDA_FALLBACK_WARNED

    if HAS_CUDA:
        try:
            apply_blur_gpu(
                frame,
                bbox,
                kernel,
                mask_scale,
                frame_w,
                frame_h,
                mask_shape,
                coverage_mask,
                segmentation_combine,
            )
            return
        except (cv2.error, AttributeError) as exc:
            HAS_CUDA = False
            if not _CUDA_FALLBACK_WARNED:
                print(f"[Renderer] OpenCV CUDA failed, falling back to CPU: {exc}")
                _CUDA_FALLBACK_WARNED = True

    apply_blur_cpu(
        frame,
        bbox,
        kernel,
        mask_scale,
        frame_w,
        frame_h,
        mask_shape,
        coverage_mask,
        segmentation_combine,
    )


def apply_full_mask_effect(
    frame: np.ndarray,
    proxy_mask: np.ndarray,
    kernel: int,
    *,
    mask_preview: bool = False,
) -> None:
    """Render a proxy-resolution full-frame mask component by component.

    Splitting into connected-component ROIs avoids blurring the entire frame
    when multiple faces occupy opposite corners of a 4K frame.
    """
    if proxy_mask is None or not np.any(proxy_mask):
        return
    frame_h, frame_w = frame.shape[:2]
    mask_h, mask_w = proxy_mask.shape[:2]
    binary = np.where(proxy_mask > 0, 255, 0).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if count <= 1:
        return
    scale_x = frame_w / mask_w
    scale_y = frame_h / mask_h
    effect = apply_mask_preview if mask_preview else apply_blur
    for label in range(1, count):
        mx = int(stats[label, cv2.CC_STAT_LEFT])
        my = int(stats[label, cv2.CC_STAT_TOP])
        mw = int(stats[label, cv2.CC_STAT_WIDTH])
        mh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if mw <= 0 or mh <= 0:
            continue
        x1 = max(0, int(np.floor(mx * scale_x)))
        y1 = max(0, int(np.floor(my * scale_y)))
        x2 = min(frame_w, int(np.ceil((mx + mw) * scale_x)))
        y2 = min(frame_h, int(np.ceil((my + mh) * scale_y)))
        if x2 <= x1 or y2 <= y1:
            continue
        comp_proxy = np.where(
            labels[my : my + mh, mx : mx + mw] == label, 255, 0
        ).astype(np.uint8)
        comp_full = (
            comp_proxy
            if (y2 - y1 == mh and x2 - x1 == mw)
            else cv2.resize(
                comp_proxy,
                (x2 - x1, y2 - y1),
                interpolation=cv2.INTER_NEAREST,
            )
        )
        effect(
            frame,
            [x1, y1, x2, y2],
            kernel,
            mask_scale=1.0,
            coverage_mask=comp_full,
            segmentation_combine="intersection",
        )


def draw_debug_box(
    frame: np.ndarray,
    bbox,
    track_id: int,
    is_predicted: bool = False,
    confidence: float | None = None,
) -> None:
    """Draw colored box + ID label on frame (mutates in place)."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    c = color_for(track_id)

    if is_predicted:
        for dx in range(x1, x2, 12):
            cv2.line(frame, (dx, y1), (min(dx + 6, x2), y1), c, 1)
        for dx in range(x1, x2, 12):
            cv2.line(frame, (dx, y2), (min(dx + 6, x2), y2), c, 1)
        for dy in range(y1, y2, 12):
            cv2.line(frame, (x1, dy), (x1, min(dy + 6, y2)), c, 1)
        for dy in range(y1, y2, 12):
            cv2.line(frame, (x2, dy), (x2, min(dy + 6, y2)), c, 1)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)

    label = f"ID:{track_id}"
    if confidence is not None:
        label += f" C:{confidence:.2f}"
    if is_predicted:
        label += " PRED"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), c, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 2), font, 0.5, (0, 0, 0), 1)
