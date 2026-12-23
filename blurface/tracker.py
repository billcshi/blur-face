"""Kalman multi-face tracker with two-stage association and bidirectional trajectory solver."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TrackResult:
    """Tracking state and the regions that must be covered for one face."""

    box: list[int]
    track_id: int
    missed: int
    is_predicted: bool
    observed_box: list[int] | None = None
    confidence: float = 1.0

    def __iter__(self):
        return iter((self.box, self.track_id, self.missed, self.is_predicted))

    @property
    def coverage_boxes(self) -> tuple[list[int], ...]:
        """Keep observed and smoothed regions separate so smoothing never uncovers a face."""
        if self.observed_box is None or self.observed_box == self.box:
            return (self.box,)
        return self.box, self.observed_box


def _linear_sum_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Return a minimum-cost rectangular assignment using Hungarian matching."""
    if cost.size == 0:
        return []
    matrix = np.asarray(cost, dtype=float)
    transposed = matrix.shape[0] > matrix.shape[1]
    if transposed:
        matrix = matrix.T
    rows, cols = matrix.shape
    u = np.zeros(rows + 1)
    v = np.zeros(cols + 1)
    p = np.zeros(cols + 1, dtype=int)
    way = np.zeros(cols + 1, dtype=int)
    for row in range(1, rows + 1):
        p[0] = row
        col0 = 0
        min_values = np.full(cols + 1, np.inf)
        used = np.zeros(cols + 1, dtype=bool)
        while True:
            used[col0] = True
            row0 = p[col0]
            delta = np.inf
            col1 = 0
            for col in range(1, cols + 1):
                if used[col]:
                    continue
                current = matrix[row0 - 1, col - 1] - u[row0] - v[col]
                if current < min_values[col]:
                    min_values[col] = current
                    way[col] = col0
                if min_values[col] < delta:
                    delta = min_values[col]
                    col1 = col
            for col in range(cols + 1):
                if used[col]:
                    u[p[col]] += delta
                    v[col] -= delta
                else:
                    min_values[col] -= delta
            col0 = col1
            if p[col0] == 0:
                break
        while True:
            col1 = way[col0]
            p[col0] = p[col1]
            col0 = col1
            if col0 == 0:
                break
    pairs = [(p[col] - 1, col - 1) for col in range(1, cols + 1) if p[col]]
    if transposed:
        return [(col, row) for row, col in pairs]
    return pairs


def _xyxy_to_cxywh(box) -> np.ndarray:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + w * 0.5, y1 + h * 0.5, w, h], dtype=float)


def _cxywh_to_xyxy(state, frame_w: int, frame_h: int) -> list[int]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(2.0, float(state[2])), max(2.0, float(state[3]))
    x1 = max(0, min(frame_w - 1, int(round(cx - w * 0.5))))
    y1 = max(0, min(frame_h - 1, int(round(cy - h * 0.5))))
    x2 = max(x1 + 1, min(frame_w, int(round(cx + w * 0.5))))
    y2 = max(y1 + 1, min(frame_h, int(round(cy + h * 0.5))))
    return [x1, y1, x2, y2]


def _box_iou(first, second) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(0.0, float(first[3]) - float(first[1]))
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(0.0, float(second[3]) - float(second[1]))
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _visible_fraction(state, frame_w: int, frame_h: int) -> float:
    cx, cy, w, h = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    if w <= 1.0 or h <= 1.0:
        return 0.0
    x1, y1, x2, y2 = cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5
    ix1, iy1 = max(0.0, x1), max(0.0, y1)
    ix2, iy2 = min(float(frame_w), x2), min(float(frame_h), y2)
    visible = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return visible / (w * h)


class _KalmanBox:
    """8-state constant-velocity Kalman filter over [cx, cy, w, h, vx, vy, vw, vh]."""

    __slots__ = ("x", "P")

    _F = np.eye(8, dtype=float)
    _F[0, 4] = 1.0
    _F[1, 5] = 1.0
    _F[2, 6] = 1.0
    _F[3, 7] = 1.0

    _H = np.zeros((4, 8), dtype=float)
    _H[0, 0] = 1.0
    _H[1, 1] = 1.0
    _H[2, 2] = 1.0
    _H[3, 3] = 1.0

    def __init__(self, box) -> None:
        cxywh = _xyxy_to_cxywh(box)
        self.x = np.zeros(8, dtype=float)
        self.x[:4] = cxywh
        scale = max(10.0, float(np.hypot(cxywh[2], cxywh[3])))
        self.P = np.diag([
            (0.05 * scale) ** 2,
            (0.05 * scale) ** 2,
            (0.05 * scale) ** 2,
            (0.05 * scale) ** 2,
            (0.20 * scale) ** 2,
            (0.20 * scale) ** 2,
            (0.08 * scale) ** 2,
            (0.08 * scale) ** 2,
        ])

    def predict(self, *, missed: int = 0) -> np.ndarray:
        """Advance state by one frame with velocity damping during misses."""
        if missed > 0:
            self.x[4:6] *= 0.85
            self.x[6:8] *= 0.70
        self.x = self._F @ self.x
        # Keep box dimensions positive.
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        scale = max(10.0, float(np.hypot(self.x[2], self.x[3])))
        q_pos = (0.04 * scale) ** 2
        q_vel = (0.08 * scale) ** 2
        q_size = (0.02 * scale) ** 2
        Q = np.diag([q_pos, q_pos, q_size, q_size, q_vel, q_vel, q_size, q_size])
        self.P = self._F @ self.P @ self._F.T + Q
        return self.x[:4].copy()

    def update(self, box, *, responsiveness: float = 0.7) -> np.ndarray:
        z = _xyxy_to_cxywh(box)
        scale = max(10.0, float(np.hypot(z[2], z[3])))
        # Higher responsiveness => lower measurement noise variance.
        r_factor = max(0.01, (1.05 - min(1.0, max(0.0, responsiveness))) * 0.12)
        r_pos = (r_factor * scale) ** 2
        r_size = (r_factor * 1.2 * scale) ** 2
        R = np.diag([r_pos, r_pos, r_size, r_size])

        y = z - self._H @ self.x
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        I = np.eye(8, dtype=float)
        self.P = (I - K @ self._H) @ self.P
        return self.x[:4].copy()

    def xyxy(self, frame_w: int, frame_h: int) -> list[int]:
        return _cxywh_to_xyxy(self.x[:4], frame_w, frame_h)


class FaceTracker:
    """Multi-face Kalman tracker with ByteTrack two-stage association.

    No optical-flow overhead: tracks position, scale, and velocity via an
    8-state Kalman filter and matches high-confidence detections first, then
    low-confidence detections to keep confirmed tracks alive through turns.
    """

    def __init__(
        self,
        lost_buffer: int = 15,
        smooth: float = 0.7,
        match_dist: float = 100.0,
        min_face_w: int = 30,
        min_face_h: int = 30,
        max_face_h_ratio: float = 1.0,
        max_aspect: float = 10.0,
        tentative_buffer: int = 1,
    ):
        self.tracks: dict[int, dict] = {}
        self.next_id = 0
        self.lost_buffer = lost_buffer
        self.smooth = smooth
        self.match_dist = match_dist
        self.min_face_w = min_face_w
        self.min_face_h = min_face_h
        self.max_face_h_ratio = max_face_h_ratio
        self.max_aspect = max_aspect
        self.tentative_buffer = tentative_buffer
        self._frame_counter = 0

    def _match(
        self,
        det_boxes: np.ndarray,
        track_ids: list[int],
        *,
        frame_w: int,
        frame_h: int,
        strict: bool = False,
    ) -> list[tuple[int, int]]:
        if len(det_boxes) == 0 or not track_ids:
            return []
        real_cost = np.full((len(det_boxes), len(track_ids)), 2.0)
        for det_index, box in enumerate(det_boxes):
            det_c = np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5])
            det_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            for track_index, track_id in enumerate(track_ids):
                state = self.tracks[track_id]
                pred_box = np.asarray(state["predicted_box"], dtype=float)
                last_obs = np.asarray(state["last_observed_box"], dtype=float)
                pred_c = np.array([(pred_box[0] + pred_box[2]) * 0.5, (pred_box[1] + pred_box[3]) * 0.5])
                last_c = np.array([(last_obs[0] + last_obs[2]) * 0.5, (last_obs[1] + last_obs[3]) * 0.5])
                dist = min(
                    float(np.linalg.norm(det_c - pred_c)),
                    float(np.linalg.norm(det_c - last_c)),
                )
                diag = max(
                    1.0,
                    float(np.hypot(pred_box[2] - pred_box[0], pred_box[3] - pred_box[1])),
                )
                pred_area = max(1.0, (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]))
                area_ratio = det_area / pred_area
                if not 0.25 <= area_ratio <= 4.0:
                    continue
                iou = max(_box_iou(box, pred_box), _box_iou(box, last_obs))
                if strict:
                    gate = max(self.match_dist * 0.6, diag * 0.85)
                    if dist <= gate and (iou >= 0.20 or dist <= diag * 0.55):
                        real_cost[det_index, track_index] = (
                            0.50 * (dist / gate) + 0.50 * (1.0 - iou)
                        )
                else:
                    gate = max(self.match_dist, diag * 1.6)
                    if dist <= gate:
                        real_cost[det_index, track_index] = (
                            0.60 * (dist / gate) + 0.40 * (1.0 - iou)
                        )
        cost = np.concatenate(
            [real_cost, np.ones((len(det_boxes), len(det_boxes)))], axis=1
        )
        matches: list[tuple[int, int]] = []
        for det_index, col in _linear_sum_assignment(cost):
            if col < len(track_ids) and real_cost[det_index, col] < 1.0:
                matches.append((det_index, track_ids[col]))
        return matches

    def update(
        self,
        detections: np.ndarray,
        frame_h: int = 1080,
        frame_w: int = 1920,
        frame_gray: np.ndarray | None = None,
        *,
        threshold: float | None = None,
        detection_ran: bool = True,
    ) -> list[TrackResult]:
        """Update tracker with (N, 4) or (N, 5) detections.

        When ``threshold`` is given and detections include scores below it,
        high-confidence detections are matched first and low-confidence
        detections are used in Stage 2 only to sustain already-confirmed tracks.
        When ``detection_ran`` is ``False`` (skipped frame under ``--detect-stride``),
        active tracks advance via Kalman prediction without incrementing ``missed``.
        """
        del frame_gray  # Kalman filter replaces optical flow
        filtered, confidences = self._filter_detections(detections, frame_h, frame_w)

        # Predict every active track forward by one frame.
        for state in self.tracks.values():
            state["observed_box"] = None
            pred_cxywh = state["kf"].predict(missed=state["missed"])
            state["predicted_box"] = _cxywh_to_xyxy(pred_cxywh, frame_w, frame_h)
            state["predicted_visible"] = _visible_fraction(pred_cxywh, frame_w, frame_h)

        assigned_tracks: set[int] = set()
        if detection_ran:
            # Split detections into high-conf and low-conf pools for two-stage matching.
            if threshold is not None and len(filtered) > 0:
                high_mask = confidences >= float(threshold)
                low_mask = ~high_mask
            else:
                high_mask = np.ones(len(filtered), dtype=bool)
                low_mask = np.zeros(len(filtered), dtype=bool)

            high_indices = np.flatnonzero(high_mask)
            low_indices = np.flatnonzero(low_mask)
            high_boxes = filtered[high_indices]
            low_boxes = filtered[low_indices]

            matched_high_local: set[int] = set()

            # Stage 1: match high-confidence detections to all tracks.
            all_track_ids = sorted(self.tracks)
            for local_di, tid in self._match(
                high_boxes, all_track_ids, frame_w=frame_w, frame_h=frame_h, strict=False
            ):
                di = int(high_indices[local_di])
                self._apply_observation(tid, filtered[di], float(confidences[di]), frame_w, frame_h)
                assigned_tracks.add(tid)
                matched_high_local.add(local_di)

            # Stage 2: match low-confidence detections to remaining confirmed tracks.
            remaining_confirmed = [
                tid
                for tid in all_track_ids
                if tid not in assigned_tracks and self.tracks[tid]["confirmed"] >= 2
            ]
            if len(low_boxes) > 0 and remaining_confirmed:
                for local_di, tid in self._match(
                    low_boxes, remaining_confirmed, frame_w=frame_w, frame_h=frame_h, strict=True
                ):
                    di = int(low_indices[local_di])
                    self._apply_observation(tid, filtered[di], float(confidences[di]), frame_w, frame_h)
                    assigned_tracks.add(tid)

            # Stage 3: spawn new tracks from unmatched high-confidence detections only.
            for local_di in range(len(high_boxes)):
                if local_di in matched_high_local:
                    continue
                di = int(high_indices[local_di])
                box = filtered[di]
                tid = self.next_id
                b = box.astype(int).tolist()
                self.tracks[tid] = {
                    "kf": _KalmanBox(box),
                    "box": b,
                    "predicted_box": b,
                    "predicted_visible": 1.0,
                    "missed": 0,
                    "confirmed": 1,
                    "observed_box": b,
                    "last_observed_box": b,
                    "confidence": float(confidences[di]),
                }
                assigned_tracks.add(tid)
                self.next_id += 1

        # Stage 4: advance unmatched tracks and remove dead/exited tracks.
        dead: list[int] = []
        for tid, state in self.tracks.items():
            if tid in assigned_tracks:
                state["missed"] = 0
                continue
            state["box"] = list(state["predicted_box"])
            exited = state["predicted_visible"] < 0.20
            if detection_ran:
                state["missed"] += 1
                expired = (
                    state["missed"] > self.lost_buffer
                    or (state["confirmed"] < 2 and state["missed"] > self.tentative_buffer)
                )
            else:
                expired = False
            if expired or exited:
                dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        self._frame_counter += 1

        results: list[TrackResult] = []
        for tid, state in self.tracks.items():
            observed = state.get("observed_box")
            results.append(
                TrackResult(
                    list(state["box"]),
                    tid,
                    state["missed"],
                    state["missed"] > 0,
                    observed,
                    float(state.get("confidence", 1.0)),
                )
            )
        return results

    def _apply_observation(
        self,
        tid: int,
        det_box: np.ndarray,
        confidence: float,
        frame_w: int,
        frame_h: int,
    ) -> None:
        state = self.tracks[tid]
        kf: _KalmanBox = state["kf"]
        updated = kf.update(det_box, responsiveness=self.smooth)
        obs = det_box.astype(int).tolist()
        state["box"] = _cxywh_to_xyxy(updated, frame_w, frame_h)
        state["observed_box"] = obs
        state["last_observed_box"] = obs
        state["confidence"] = confidence
        state["confirmed"] += 1

    def _filter_detections(self, detections, frame_h: int, frame_w: int):
        """Remove detections that can't be faces (too small/big/extreme aspect)."""
        if len(detections) == 0:
            return np.empty((0, 4)), np.empty(0)
        keep = []
        confidences = []
        max_h_px = int(frame_h * self.max_face_h_ratio)
        for detection in detections:
            if len(detection) < 4 or not np.all(np.isfinite(detection[:4])):
                continue
            raw_x1, raw_y1, raw_x2, raw_y2 = detection[:4]
            x1, x2 = sorted((raw_x1, raw_x2))
            y1, y2 = sorted((raw_y1, raw_y2))
            x1, x2 = max(0, x1), min(frame_w, x2)
            y1, y2 = max(0, y1), min(frame_h, y2)
            w, h = x2 - x1, y2 - y1
            if w < self.min_face_w or h < self.min_face_h:
                continue
            if h > max_h_px:
                continue
            if max(w, h) / max(min(w, h), 1) > self.max_aspect:
                continue
            keep.append(np.array([x1, y1, x2, y2], dtype=float))
            confidence = (
                float(detection[4])
                if len(detection) >= 5 and np.isfinite(detection[4])
                else 1.0
            )
            confidences.append(max(0.0, min(1.0, confidence)))
        if not keep:
            return np.empty((0, 4)), np.empty(0)
        return np.array(keep), np.array(confidences)

    @property
    def active_count(self) -> int:
        return len(self.tracks)

    @property
    def predicted_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t["missed"] > 0)

    def reset(self) -> None:
        """Discard all identity history at a scene cut."""
        self.tracks.clear()


@dataclass(frozen=True, slots=True)
class SolvedTrackFrame:
    """One solved track entry for a specific frame after bidirectional pass."""

    frame_index: int
    scene_id: int
    track_id: int
    box: list[int]
    observed_box: list[int] | None
    confidence: float
    threshold: float
    is_backfilled: bool = False
    is_released: bool = False

    @property
    def observed(self) -> bool:
        return self.observed_box is not None

    @property
    def coverage_boxes(self) -> tuple[list[int], ...]:
        if self.observed_box is None or self.observed_box == self.box:
            return (self.box,)
        return self.box, self.observed_box


class TrajectorySolver:
    """Offline scene-scoped bidirectional trajectory smoother and predictor.

    Operates purely on bounding-box coordinates (milliseconds for an entire
    video) and provides:
    1. Internal gap interpolation between real observations of the same track.
    2. Zero-phase forward-backward smoothing (eliminates EMA trailing lag).
    3. Bounded head backfill (reverse velocity extrapolation before first detection).
    4. Bounded tail release (damped forward extrapolation after last detection).
    """

    def __init__(
        self,
        *,
        backfill_frames: int = 10,
        release_hold_frames: int = 5,
        smooth_alpha: float = 0.65,
        max_gap_interpolate: int = 30,
    ) -> None:
        self.backfill_frames = max(0, int(backfill_frames))
        self.release_hold_frames = max(0, int(release_hold_frames))
        self.smooth_alpha = float(max(0.1, min(1.0, smooth_alpha)))
        self.max_gap_interpolate = max(0, int(max_gap_interpolate))

    @staticmethod
    def _zero_phase_smooth(states: np.ndarray, alpha: float) -> np.ndarray:
        """Forward-backward exponential smoothing with zero phase lag."""
        n = len(states)
        if n <= 2 or alpha >= 0.999:
            return states.copy()
        fwd = np.empty_like(states)
        fwd[0] = states[0]
        for i in range(1, n):
            fwd[i] = alpha * states[i] + (1.0 - alpha) * fwd[i - 1]
        bwd = np.empty_like(states)
        bwd[-1] = fwd[-1]
        for i in range(n - 2, -1, -1):
            bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
        return bwd

    @staticmethod
    def _estimate_velocity(
        frames: list[int],
        states: np.ndarray,
        *,
        from_start: bool,
    ) -> np.ndarray:
        """Estimate clamped per-frame [vx, vy, vw, vh] from boundary samples."""
        if len(frames) < 2:
            return np.zeros(4, dtype=float)
        window = min(5, len(frames))
        if from_start:
            f_slice = frames[:window]
            s_slice = states[:window]
        else:
            f_slice = frames[-window:]
            s_slice = states[-window:]
        dt = float(f_slice[-1] - f_slice[0])
        if dt <= 0:
            return np.zeros(4, dtype=float)
        vel = (s_slice[-1] - s_slice[0]) / dt
        anchor = s_slice[0] if from_start else s_slice[-1]
        diag = max(10.0, float(np.hypot(anchor[2], anchor[3])))
        max_pos_speed = diag * 0.30
        max_size_speed = diag * 0.08
        pos_speed = float(np.hypot(vel[0], vel[1]))
        if pos_speed > max_pos_speed:
            vel[:2] *= max_pos_speed / pos_speed
        vel[2] = float(np.clip(vel[2], -max_size_speed, max_size_speed))
        vel[3] = float(np.clip(vel[3], -max_size_speed, max_size_speed))
        return vel

    def solve(
        self,
        raw_observations: list[tuple[int, int, list[TrackResult], float]],
        frame_shape: tuple[int, int],
    ) -> list[list[SolvedTrackFrame]]:
        """Solve trajectories for all frames in a video.

        Args:
            raw_observations: list of ``(frame_index, scene_id, tracks, threshold)``
                ordered by ``frame_index`` from 0..N-1.
            frame_shape: ``(height, width)`` of the source video.

        Returns:
            List of length ``N`` where index ``f`` holds the solved tracks for frame ``f``.
        """
        total_frames = len(raw_observations)
        if total_frames == 0:
            return []
        frame_h, frame_w = frame_shape
        frame_scenes = [entry[1] for entry in raw_observations]
        frame_thresholds = [entry[3] for entry in raw_observations]

        # Compute [start, end] inclusive frame bounds for every scene_id.
        scene_bounds: dict[int, tuple[int, int]] = {}
        for f_idx, scene_id in enumerate(frame_scenes):
            if scene_id not in scene_bounds:
                scene_bounds[scene_id] = (f_idx, f_idx)
            else:
                scene_bounds[scene_id] = (scene_bounds[scene_id][0], f_idx)

        # Group observed records by (scene_id, track_id).
        # Also keep predicted-only frames when a track has observations so we
        # know which frames were already covered if needed.
        observed_by_track: dict[tuple[int, int], dict[int, tuple[list[int], float]]] = defaultdict(dict)
        for frame_index, scene_id, tracks, _threshold in raw_observations:
            for tr in tracks:
                if tr.observed_box is not None:
                    observed_by_track[(scene_id, tr.track_id)][frame_index] = (
                        list(tr.observed_box),
                        float(tr.confidence),
                    )

        per_frame: list[list[SolvedTrackFrame]] = [[] for _ in range(total_frames)]

        # First pass: build observed + interpolated + zero-phase-smoothed spans
        # for every (scene_id, track_id).
        track_spans: dict[tuple[int, int], tuple[list[int], np.ndarray, float]] = {}
        for (scene_id, track_id), obs_map in sorted(observed_by_track.items()):
            obs_frames = sorted(obs_map)
            if not obs_frames:
                continue

            # Split into continuous segments whenever an internal gap exceeds max_gap_interpolate.
            segments: list[list[int]] = [[obs_frames[0]]]
            for f in obs_frames[1:]:
                if f - segments[-1][-1] - 1 <= self.max_gap_interpolate:
                    segments[-1].append(f)
                else:
                    segments.append([f])

            for seg_obs in segments:
                seg_start, seg_end = seg_obs[0], seg_obs[-1]
                dense_frames = list(range(seg_start, seg_end + 1))
                dense_states = np.empty((len(dense_frames), 4), dtype=float)
                dense_conf = np.empty(len(dense_frames), dtype=float)

                # Fill observed anchors and linearly interpolate internal gaps.
                for idx_in_obs, f_a in enumerate(seg_obs):
                    box_a, conf_a = obs_map[f_a]
                    state_a = _xyxy_to_cxywh(box_a)
                    dense_states[f_a - seg_start] = state_a
                    dense_conf[f_a - seg_start] = conf_a
                    if idx_in_obs + 1 < len(seg_obs):
                        f_b = seg_obs[idx_in_obs + 1]
                        if f_b > f_a + 1:
                            box_b, conf_b = obs_map[f_b]
                            state_b = _xyxy_to_cxywh(box_b)
                            span = float(f_b - f_a)
                            for f_mid in range(f_a + 1, f_b):
                                t = (f_mid - f_a) / span
                                dense_states[f_mid - seg_start] = (1.0 - t) * state_a + t * state_b
                                dense_conf[f_mid - seg_start] = (1.0 - t) * conf_a + t * conf_b

                smoothed = self._zero_phase_smooth(dense_states, self.smooth_alpha)
                for offset, f_idx in enumerate(dense_frames):
                    obs_entry = obs_map.get(f_idx)
                    obs_box = obs_entry[0] if obs_entry is not None else None
                    box = _cxywh_to_xyxy(smoothed[offset], frame_w, frame_h)
                    per_frame[f_idx].append(
                        SolvedTrackFrame(
                            frame_index=f_idx,
                            scene_id=scene_id,
                            track_id=track_id,
                            box=box,
                            observed_box=obs_box,
                            confidence=float(dense_conf[offset]),
                            threshold=float(frame_thresholds[f_idx]),
                        )
                    )
                # Keep the earliest/latest segment info for bounded head/tail extrapolation.
                key = (scene_id, track_id)
                if key not in track_spans:
                    track_spans[key] = (dense_frames, smoothed, float(dense_conf[0]))
                else:
                    prev_frames, prev_states, prev_conf = track_spans[key]
                    track_spans[key] = (
                        prev_frames + dense_frames,
                        np.vstack([prev_states, smoothed]),
                        prev_conf,
                    )

        # Second pass: bounded head backfill & tail release with overlap checking
        # against already-solved tracks in the target frames.
        for (scene_id, track_id), (frames, states, _) in sorted(track_spans.items()):
            scene_start, scene_end = scene_bounds[scene_id]
            obs_map = observed_by_track[(scene_id, track_id)]
            first_f = frames[0]
            last_f = frames[-1]

            # Head backfill (reverse extrapolation before first observation).
            if self.backfill_frames > 0 and first_f > scene_start:
                vel = self._estimate_velocity(frames, states, from_start=True)
                curr = states[0].copy()
                seed_conf = float(obs_map[first_f][1]) if first_f in obs_map else 1.0
                for step in range(1, self.backfill_frames + 1):
                    target_f = first_f - step
                    if target_f < scene_start or frame_scenes[target_f] != scene_id:
                        break
                    damping = 0.90 ** (step - 1)
                    curr = curr - vel * damping
                    curr[2] = max(4.0, curr[2])
                    curr[3] = max(4.0, curr[3])
                    if _visible_fraction(curr, frame_w, frame_h) < 0.25:
                        break
                    box = _cxywh_to_xyxy(curr, frame_w, frame_h)
                    if any(
                        other.track_id != track_id and _box_iou(box, other.box) >= 0.20
                        for other in per_frame[target_f]
                    ):
                        break
                    per_frame[target_f].append(
                        SolvedTrackFrame(
                            frame_index=target_f,
                            scene_id=scene_id,
                            track_id=track_id,
                            box=box,
                            observed_box=None,
                            confidence=seed_conf,
                            threshold=float(frame_thresholds[target_f]),
                            is_backfilled=True,
                        )
                    )

            # Tail release (damped forward extrapolation after last observation).
            if self.release_hold_frames > 0 and last_f < scene_end:
                vel = self._estimate_velocity(frames, states, from_start=False)
                curr = states[-1].copy()
                seed_conf = float(obs_map[last_f][1]) if last_f in obs_map else 1.0
                for step in range(1, self.release_hold_frames + 1):
                    target_f = last_f + step
                    if target_f > scene_end or frame_scenes[target_f] != scene_id:
                        break
                    damping = 0.85 ** (step - 1)
                    curr = curr + vel * damping
                    curr[2] = max(4.0, curr[2])
                    curr[3] = max(4.0, curr[3])
                    if _visible_fraction(curr, frame_w, frame_h) < 0.25:
                        break
                    box = _cxywh_to_xyxy(curr, frame_w, frame_h)
                    if any(
                        other.track_id != track_id and _box_iou(box, other.box) >= 0.20
                        for other in per_frame[target_f]
                    ):
                        break
                    per_frame[target_f].append(
                        SolvedTrackFrame(
                            frame_index=target_f,
                            scene_id=scene_id,
                            track_id=track_id,
                            box=box,
                            observed_box=None,
                            confidence=seed_conf,
                            threshold=float(frame_thresholds[target_f]),
                            is_released=True,
                        )
                    )

        # Deterministic track ordering per frame.
        for frame_tracks in per_frame:
            frame_tracks.sort(key=lambda item: item.track_id)
        return per_frame
