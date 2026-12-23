"""Scene-cut detection, crossing guards, SAM mask validation, and fast box-guided smoothing."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .renderer import _coverage_mask as _render_shape_mask

MOTION_MAX_SIDE = 480
SAM_CHUNK_CACHE_LIMIT_BYTES = 512 * 1024**2
SAM_MIN_BOX_COVERAGE = 0.50
SAM_MIN_AXIS_SPAN = 0.60
SAM_MIN_DENSE_AXIS_FRACTION = 0.45


def proxy_shape_for(source_shape: tuple[int, int]) -> tuple[int, int]:
    """Return bounded (height, width) with longest side <= MOTION_MAX_SIDE."""
    height, width = int(source_shape[0]), int(source_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("source shape must be positive")
    scale = min(1.0, MOTION_MAX_SIDE / max(height, width))
    return (
        max(1, int(round(height * scale))),
        max(1, int(round(width * scale))),
    )


def scale_box(
    box,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> list[int]:
    """Scale an [x1, y1, x2, y2] box from source_shape to target_shape (fail-closed)."""
    source_h, source_w = source_shape
    target_h, target_w = target_shape
    sx = target_w / source_w
    sy = target_h / source_h
    x1 = max(0, min(target_w - 1, math.floor(float(box[0]) * sx)))
    y1 = max(0, min(target_h - 1, math.floor(float(box[1]) * sy)))
    x2 = max(0, min(target_w, math.ceil(float(box[2]) * sx)))
    y2 = max(0, min(target_h, math.ceil(float(box[3]) * sy)))
    if float(box[2]) > float(box[0]):
        x2 = max(x1 + 1, x2)
    if float(box[3]) > float(box[1]):
        y2 = max(y1 + 1, y2)
    return [x1, y1, min(target_w, x2), min(target_h, y2)]


class SceneCutDetector:
    """Fast conservative cut detector combining histogram, luma, and chroma."""

    def __init__(self, sensitivity: float = 0.55) -> None:
        if not 0.0 <= sensitivity <= 1.0:
            raise ValueError("scene-cut sensitivity must be between 0 and 1")
        self.sensitivity = float(sensitivity)
        self._previous: tuple[np.ndarray, np.ndarray | None] | None = None

    def update(self, frame: np.ndarray) -> bool:
        fh, fw = frame.shape[:2]
        if min(fh, fw) >= 720:
            stride = max(2, min(fh // 180, fw // 320))
            sampled = frame[::stride, ::stride]
        else:
            sampled = frame
        current = cv2.resize(sampled, (160, 90), interpolation=cv2.INTER_AREA)
        if current.ndim == 3:
            current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            current_chroma = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)[..., 1:]
        else:
            current_gray = current
            current_chroma = None
        previous = self._previous
        self._previous = (current_gray, current_chroma)
        if previous is None:
            return False
        previous_gray, previous_chroma = previous
        hist_a = cv2.calcHist([previous_gray], [0], None, [32], [0, 256])
        hist_b = cv2.calcHist([current_gray], [0], None, [32], [0, 256])
        cv2.normalize(hist_a, hist_a, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(hist_b, hist_b, alpha=1.0, norm_type=cv2.NORM_L1)
        histogram_distance = cv2.compareHist(
            hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA
        )
        changed = float(np.mean(cv2.absdiff(previous_gray, current_gray) > 35))
        previous_std = float(previous_gray.std())
        current_std = float(current_gray.std())
        correlation = (
            float(
                np.corrcoef(
                    previous_gray.ravel(), current_gray.ravel()
                )[0, 1]
            )
            if previous_std > 1e-6 and current_std > 1e-6
            else 0.0
        )
        chroma_distance = (
            float(
                np.mean(
                    np.linalg.norm(
                        current_chroma.astype(np.float32)
                        - previous_chroma.astype(np.float32),
                        axis=2,
                    )
                )
            )
            if current_chroma is not None and previous_chroma is not None
            else 0.0
        )
        threshold = 0.72 - 0.34 * self.sensitivity
        return bool(
            (
                histogram_distance >= threshold
                and changed >= max(0.28, threshold * 0.72)
            )
            or (
                changed >= 0.82 - 0.25 * self.sensitivity
                and correlation < 0.15
            )
            or chroma_distance >= 34.0 - 18.0 * self.sensitivity
        )

    def reset(self) -> None:
        self._previous = None


def box_iou(first, second) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def box_overlap_over_smaller(first, second) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    smaller = min(first_area, second_area)
    return intersection / smaller if smaller else 0.0


def ambiguous_track_ids(records) -> set[int]:
    """Return track IDs whose boxes overlap enough to make identity history unsafe."""
    ambiguous: set[int] = set()
    for index, first in enumerate(records):
        for second in records[index + 1 :]:
            first_c = np.array(
                ((first.box[0] + first.box[2]) * 0.5, (first.box[1] + first.box[3]) * 0.5)
            )
            second_c = np.array(
                ((second.box[0] + second.box[2]) * 0.5, (second.box[1] + second.box[3]) * 0.5)
            )
            first_diag = np.hypot(first.box[2] - first.box[0], first.box[3] - first.box[1])
            second_diag = np.hypot(second.box[2] - second.box[0], second.box[3] - second.box[1])
            proximity = min(first_diag, second_diag) * 0.75
            if (
                box_iou(first.box, second.box) >= 0.05
                or box_overlap_over_smaller(first.box, second.box) >= 0.10
                or float(np.linalg.norm(first_c - second_c)) <= proximity
            ):
                ambiguous.update((first.track_id, second.track_id))
    return ambiguous


def validate_sam_mask(mask: np.ndarray, box) -> bool:
    """Reject sparse, fragmented, sliver, or drifted SAM masks (runs fast at proxy res)."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        return False
    foreground = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    height, width = foreground.shape
    x1 = max(0, min(width, int(np.floor(box[0]))))
    y1 = max(0, min(height, int(np.floor(box[1]))))
    x2 = max(0, min(width, int(np.ceil(box[2]))))
    y2 = max(0, min(height, int(np.ceil(box[3]))))
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    total_area = int(np.count_nonzero(foreground))
    if box_area <= 0 or total_area <= 0:
        return False
    overlap_area = int(np.count_nonzero(foreground[y1:y2, x1:x2]))
    if overlap_area / box_area < SAM_MIN_BOX_COVERAGE:
        return False
    if overlap_area / total_area < 0.20 or total_area / box_area > 4.0:
        return False

    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    if component_count <= 1:
        return False
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])
    if largest_area / total_area < 0.60:
        return False

    component_in_box = labels[y1:y2, x1:x2] == largest_label
    component_rows, component_columns = np.nonzero(component_in_box)
    if not len(component_rows):
        return False
    box_height = y2 - y1
    box_width = x2 - x1
    horizontal_span = int(component_columns.max()) - int(component_columns.min()) + 1
    vertical_span = int(component_rows.max()) - int(component_rows.min()) + 1
    if (
        horizontal_span / box_width < SAM_MIN_AXIS_SPAN
        or vertical_span / box_height < SAM_MIN_AXIS_SPAN
    ):
        return False

    dense_rows = np.count_nonzero(
        np.count_nonzero(component_in_box, axis=1) >= max(1, round(box_width * 0.20))
    )
    dense_columns = np.count_nonzero(
        np.count_nonzero(component_in_box, axis=0) >= max(1, round(box_height * 0.20))
    )
    if (
        dense_rows / box_height < SAM_MIN_DENSE_AXIS_FRACTION
        or dense_columns / box_width < SAM_MIN_DENSE_AXIS_FRACTION
    ):
        return False

    core_x1 = x1 + round(box_width * 0.20)
    core_x2 = x1 + round(box_width * 0.80)
    core_y1 = y1 + round(box_height * 0.15)
    core_y2 = y1 + round(box_height * 0.85)
    if not np.any(labels[core_y1:core_y2, core_x1:core_x2] == largest_label):
        return False

    mask_center = np.asarray(centroids[largest_label], dtype=float)
    box_center = np.array(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))
    diagonal = max(1.0, np.hypot(box[2] - box[0], box[3] - box[1]))
    return bool(np.linalg.norm(mask_center - box_center) <= diagonal * 0.55)


def rasterize_geometry_mask(
    target_shape: tuple[int, int],
    boxes: tuple[list[int], ...] | list[list[int]],
    source_shape: tuple[int, int],
    *,
    mask_scale: float = 1.0,
    mask_shape: str = "rounded-rect",
) -> np.ndarray:
    """Rasterize configured geometric coverage at proxy resolution."""
    target_h, target_w = target_shape
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    for raw_box in boxes:
        sbox = scale_box(raw_box, source_shape, target_shape)
        x1, x2 = sorted((sbox[0], sbox[2]))
        y1, y2 = sorted((sbox[1], sbox[3]))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        bx1 = max(0, int(np.floor(x1 - w * (mask_scale - 1.0) * 0.5)))
        by1 = max(0, int(np.floor(y1 - h * (mask_scale - 1.0) * 0.5)))
        bx2 = min(target_w, int(np.ceil(x2 + w * (mask_scale - 1.0) * 0.5)))
        by2 = min(target_h, int(np.ceil(y2 + h * (mask_scale - 1.0) * 0.5)))
        rw, rh = bx2 - bx1, by2 - by1
        if rw <= 0 or rh <= 0:
            continue
        inner = (
            max(0, x1 - bx1),
            max(0, y1 - by1),
            min(rw, x2 - bx1),
            min(rh, y2 - by1),
        )
        patch = _render_shape_mask(rw, rh, inner, mask_shape)
        canvas[by1:by2, bx1:bx2] = cv2.bitwise_or(canvas[by1:by2, bx1:bx2], patch)
    return canvas


def _warp_by_boxes(
    array: np.ndarray,
    src_box: list[int],
    dst_box: list[int],
    *,
    border_value: int = 0,
) -> np.ndarray | None:
    """Align a proxy-resolution mask or age map using the solved box transform (<0.05ms)."""
    sw = max(1.0, float(src_box[2] - src_box[0]))
    sh = max(1.0, float(src_box[3] - src_box[1]))
    dw = max(1.0, float(dst_box[2] - dst_box[0]))
    dh = max(1.0, float(dst_box[3] - dst_box[1]))
    sx = dw / sw
    sy = dh / sh
    if not (0.45 <= sx <= 2.2 and 0.45 <= sy <= 2.2):
        return None
    src_cx = (src_box[0] + src_box[2]) * 0.5
    src_cy = (src_box[1] + src_box[3]) * 0.5
    dst_cx = (dst_box[0] + dst_box[2]) * 0.5
    dst_cy = (dst_box[1] + dst_box[3]) * 0.5
    tx = dst_cx - sx * src_cx
    ty = dst_cy - sy * src_cy
    matrix = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    h, w = array.shape[:2]
    return cv2.warpAffine(
        array,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _blend_toward_geometry(
    anchor: np.ndarray,
    expanded: np.ndarray,
    step: int,
    total_steps: int,
) -> np.ndarray:
    """Smoothly expand a validated propagated contour toward full geometry."""
    if total_steps <= 0 or step >= total_steps:
        return expanded
    margin = (expanded > 0) & (anchor == 0)
    if not np.any(margin):
        return anchor
    distance = cv2.distanceTransform(
        np.where(anchor == 0, 255, 0).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )
    farthest = float(distance[margin].max())
    if farthest <= 0:
        return anchor
    admitted = margin & (distance <= farthest * step / total_steps)
    return np.where((anchor > 0) | admitted, 255, 0).astype(np.uint8)


class BoxGuidedMaskSmoother:
    """O(1)-RAM per-scene temporal mask stabilizer using trajectory-guided alignment.

    Replaces multi-pass CPU Farneback optical flow with sub-millisecond
    box-guided affine alignment while strictly preserving fail-closed privacy:
    - Scoped to ``(scene_id, track_id)``; resets completely on scene cuts.
    - Never transfers raw history across ambiguous/crossing track IDs.
    - On intermittent SAM failure, warps the last valid mask only while it
      passes ``validate_sam_mask`` against the current box, blending smoothly
      toward full geometry over ``release_hold_frames``; otherwise immediate
      geometric coverage.
    - On valid SAM frames, applies asymmetric hysteresis so new foreground
      enters immediately while jittery edge drops decay over ``release_hold_frames``.
    """

    def __init__(
        self,
        *,
        release_hold_frames: int = 5,
        mask_scale: float = 1.5,
        mask_shape: str = "rounded-rect",
        segmentation_combine: str = "union",
    ) -> None:
        self.release_hold_frames = max(0, int(release_hold_frames))
        self.mask_scale = float(mask_scale)
        self.mask_shape = str(mask_shape)
        self.segmentation_combine = str(segmentation_combine)
        self._scene_id: int | None = None
        # track_id -> dict(mask, box, hold_age, failure_age)
        self._state: dict[int, dict] = {}

    def reset(self) -> None:
        self._state.clear()

    def compose_frame(
        self,
        *,
        scene_id: int,
        tracks,
        raw_sam_masks: dict[int, np.ndarray | None],
        ambiguous_ids: set[int],
        source_shape: tuple[int, int],
        proxy_shape: tuple[int, int],
    ) -> np.ndarray:
        """Stabilize per-track masks, apply combination policy, and merge into one frame mask."""
        if self._scene_id != scene_id:
            self.reset()
            self._scene_id = scene_id

        active_ids = {t.track_id for t in tracks}
        for stale_id in list(self._state):
            if stale_id not in active_ids:
                del self._state[stale_id]

        canvas = np.zeros(proxy_shape, dtype=np.uint8)

        for track in tracks:
            tid = track.track_id
            proxy_box = scale_box(track.box, source_shape, proxy_shape)
            expanded_geom = rasterize_geometry_mask(
                proxy_shape,
                track.coverage_boxes,
                source_shape,
                mask_scale=self.mask_scale,
                mask_shape=self.mask_shape,
            )
            core_geom = rasterize_geometry_mask(
                proxy_shape,
                track.coverage_boxes,
                source_shape,
                mask_scale=1.0,
                mask_shape="rectangle",
            )

            # Ambiguous crossings never reuse or record identity-owned history.
            if tid in ambiguous_ids:
                self._state.pop(tid, None)
                canvas = cv2.bitwise_or(canvas, expanded_geom)
                continue

            raw = raw_sam_masks.get(tid)
            if raw is not None:
                if raw.shape != proxy_shape:
                    raw = cv2.resize(
                        raw,
                        (proxy_shape[1], proxy_shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                if not np.any(raw) or not validate_sam_mask(raw, proxy_box):
                    raw = None

            prev = self._state.get(tid)
            aligned_prev = None
            aligned_age = None
            if prev is not None and self.release_hold_frames > 0:
                aligned_prev = _warp_by_boxes(
                    prev["mask"], prev["box"], proxy_box, border_value=0
                )
                if aligned_prev is not None:
                    aligned_age = _warp_by_boxes(
                        prev["hold_age"], prev["box"], proxy_box, border_value=255
                    )

            if raw is None:
                # Missing/failed SAM mask: fail closed.
                # Only use a validated warped mask while blending toward full geometry.
                failure_age = (prev["failure_age"] + 1) if prev is not None else 1
                if (
                    aligned_prev is not None
                    and self.release_hold_frames > 0
                    and failure_age <= self.release_hold_frames
                    and validate_sam_mask(aligned_prev, proxy_box)
                ):
                    stable = _blend_toward_geometry(
                        aligned_prev,
                        expanded_geom,
                        failure_age,
                        self.release_hold_frames,
                    )
                    self._state[tid] = {
                        "mask": stable,
                        "box": proxy_box,
                        "hold_age": np.zeros(proxy_shape, dtype=np.uint8),
                        "failure_age": failure_age,
                    }
                    track_mask = stable
                else:
                    self._state.pop(tid, None)
                    track_mask = expanded_geom
                canvas = cv2.bitwise_or(canvas, track_mask)
                continue

            # Valid SAM mask: apply fast asymmetric hysteresis.
            raw_bin = np.where(raw > 0, 255, 0).astype(np.uint8)
            if aligned_prev is not None and self.release_hold_frames > 0:
                # Clip held history to current expanded geometry so rapid motion
                # cannot leave remote trails.
                missing = (aligned_prev > 0) & (raw_bin == 0) & (expanded_geom > 0)
                age_map = (
                    aligned_age
                    if aligned_age is not None and aligned_age.shape == proxy_shape
                    else np.zeros(proxy_shape, dtype=np.uint8)
                )
                hold_age = np.where(
                    raw_bin > 0,
                    0,
                    np.minimum(255, age_map.astype(np.uint16) + missing.astype(np.uint16)),
                ).astype(np.uint8)
                held = missing & (hold_age <= self.release_hold_frames)
                stable = np.where((raw_bin > 0) | held, 255, 0).astype(np.uint8)
            else:
                stable = raw_bin
                hold_age = np.zeros(proxy_shape, dtype=np.uint8)

            # Re-validate after temporal stabilization before applying policy.
            if not validate_sam_mask(stable, proxy_box):
                self._state.pop(tid, None)
                canvas = cv2.bitwise_or(canvas, expanded_geom)
                continue

            self._state[tid] = {
                "mask": stable,
                "box": proxy_box,
                "hold_age": hold_age,
                "failure_age": 0,
            }
            track_mask = self._apply_policy(stable, core_geom, expanded_geom)
            canvas = cv2.bitwise_or(canvas, track_mask)

        return canvas

    def _apply_policy(
        self,
        stable: np.ndarray,
        core_geom: np.ndarray,
        expanded_geom: np.ndarray,
    ) -> np.ndarray:
        if self.segmentation_combine == "union":
            return cv2.bitwise_or(stable, core_geom)
        if self.segmentation_combine == "intersection":
            clipped = cv2.bitwise_and(stable, core_geom)
            core_area = np.count_nonzero(core_geom)
            if core_area and np.count_nonzero(clipped) / core_area < 0.25:
                return expanded_geom
            if not np.any(clipped):
                return expanded_geom
            return clipped
        # mask-only
        return stable if np.any(stable) else expanded_geom
