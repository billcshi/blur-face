"""Optional fast ROI face-mask engines: SegFormer Face Parsing and MediaPipe Face Mesh.

Both engines operate per-face on expanded ROIs rather than encoding the full 4K
frame, return proxy-resolution binary masks for ``BoxGuidedMaskSmoother``, and
fail closed (returning ``None`` / ``{}``) so the pipeline falls back to geometry
whenever a face cannot be confidently contoured.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .sam2_segmenter import _clean_sam_mask, _device, _load_pretrained
from .temporal import scale_box


class FaceSegmenterError(RuntimeError):
    """Raised when an optional ROI face-mask engine cannot be initialized."""


# Canonical 36-point MediaPipe Face Mesh outer oval contour (clockwise).
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# CelebAMask-HQ / SegFormer face-parsing labels belonging to the face itself.
_FACE_LABEL_TOKENS = frozenset({
    "skin",
    "nose",
    "eye_g",
    "eyeglasses",
    "glasses",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "face",
})


def _face_parsing_imports():
    try:
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
        )
    except (ImportError, OSError) as exc:
        raise FaceSegmenterError(
            "Face Parsing requires PyTorch and Transformers; "
            "install them via ./install-sam2.sh (or pip install transformers torch)."
        ) from exc
    return torch, AutoImageProcessor, AutoModelForSemanticSegmentation


def _mediapipe_imports():
    try:
        import mediapipe as mp
    except (ImportError, OSError) as exc:
        raise FaceSegmenterError(
            "MediaPipe Face Mesh is not installed; install it with: "
            "pip install mediapipe"
        ) from exc
    return mp


def _expanded_roi_bounds(
    box,
    frame_h: int,
    frame_w: int,
    expand: float = 1.8,
) -> tuple[int, int, int, int] | None:
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    w, h = x2 - x1, y2 - y1
    if w < 2.0 or h < 2.0:
        return None
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    half_w = w * expand * 0.5
    half_h = h * expand * 0.5
    rx1 = max(0, int(np.floor(cx - half_w)))
    ry1 = max(0, int(np.floor(cy - half_h)))
    rx2 = min(frame_w, int(np.ceil(cx + half_w)))
    ry2 = min(frame_h, int(np.ceil(cy + half_h)))
    if rx2 - rx1 < 4 or ry2 - ry1 < 4:
        return None
    return rx1, ry1, rx2, ry2


class FaceParsingSegmenter:
    """Batched GPU semantic face-parsing engine (e.g. SegFormer / BiSeNet on HF).

    Crops expanded head ROIs for all non-ambiguous tracks in a frame and runs
    a single batched forward pass on GPU/CPU, typically 5x-20x faster than
    full-frame SAM 2.1 while cleanly separating facial features from background.
    """

    def __init__(
        self,
        model: str | Path = "jonathandinu/face-parsing",
        device: str = "auto",
        offline: bool = False,
    ) -> None:
        self._torch, processor_cls, model_cls = _face_parsing_imports()
        self.device = _device(self._torch, device)
        self.model_name = str(model)
        if not self.model_name.strip():
            raise FaceSegmenterError("face-parsing model cannot be empty")
        source_path = Path(self.model_name).expanduser()
        source = str(source_path.resolve()) if source_path.exists() else self.model_name
        try:
            self._processor = _load_pretrained(processor_cls, source, offline)
            self._model = (
                _load_pretrained(model_cls, source, offline)
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            mode = " from the local cache" if offline else ""
            raise FaceSegmenterError(
                f"unable to load face-parsing model {self.model_name!r}{mode}: {exc}"
            ) from exc
        self._face_label_ids = self._resolve_face_label_ids()
        self.last_error: str | None = None

    def _resolve_face_label_ids(self) -> tuple[int, ...]:
        config = getattr(self._model, "config", None)
        id2label = getattr(config, "id2label", None)
        if isinstance(id2label, dict) and id2label:
            matched = [
                int(label_id)
                for label_id, name in id2label.items()
                if str(name).strip().lower() in _FACE_LABEL_TOKENS
            ]
            if matched:
                return tuple(sorted(matched))
        # Standard CelebAMask-HQ fallback (1..12: skin..lips, excluding background/neck/hair/hat)
        return (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

    def segment_frame(
        self,
        frame_bgr: np.ndarray,
        tracks,
        ambiguous_ids: set[int],
        *,
        proxy_shape: tuple[int, int],
        dilation_ratio: float = 0.12,
    ) -> dict[int, np.ndarray | None]:
        """Run one batched semantic face-parsing pass for all eligible tracks."""
        self.last_error = None
        if not tracks:
            return {}
        try:
            src_h, src_w = frame_bgr.shape[:2]
            proxy_h, proxy_w = proxy_shape
            crops_rgb: list[np.ndarray] = []
            meta: list[tuple[int, tuple[int, int, int, int], list[int]]] = []
            for track in tracks:
                tid = track.track_id
                if tid in ambiguous_ids:
                    continue
                ref_box = track.observed_box or track.box
                roi_bounds = _expanded_roi_bounds(ref_box, src_h, src_w, expand=1.8)
                if roi_bounds is None:
                    continue
                rx1, ry1, rx2, ry2 = roi_bounds
                crops_rgb.append(
                    cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2RGB)
                )
                meta.append((tid, roi_bounds, list(ref_box)))

            if not crops_rgb:
                return {}

            inputs = self._processor(images=crops_rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            autocast = (
                self._torch.autocast("cuda", dtype=self._torch.bfloat16)
                if self.device.type == "cuda"
                else nullcontext()
            )
            with self._torch.inference_mode(), autocast:
                outputs = self._model(**inputs)
            logits = outputs.logits.detach().to("cpu").float()
            pred_labels = logits.argmax(dim=1).numpy()

            results: dict[int, np.ndarray | None] = {}
            face_ids = np.asarray(self._face_label_ids, dtype=pred_labels.dtype)
            for idx, (tid, roi_bounds, ref_box) in enumerate(meta):
                label_map = pred_labels[idx]
                face_roi_mask = np.isin(label_map, face_ids).astype(np.uint8) * 255
                if not np.any(face_roi_mask):
                    results[tid] = None
                    continue
                p_roi = scale_box(roi_bounds, (src_h, src_w), proxy_shape)
                px1, py1, px2, py2 = p_roi
                px1, px2 = max(0, px1), min(proxy_w, px2)
                py1, py2 = max(0, py1), min(proxy_h, py2)
                if px2 <= px1 or py2 <= py1:
                    results[tid] = None
                    continue
                resized_roi = cv2.resize(
                    face_roi_mask,
                    (px2 - px1, py2 - py1),
                    interpolation=cv2.INTER_NEAREST,
                )
                full_proxy = np.zeros((proxy_h, proxy_w), dtype=np.uint8)
                full_proxy[py1:py2, px1:px2] = resized_roi
                p_inner = tuple(scale_box(ref_box, (src_h, src_w), proxy_shape))
                cleaned, _ = _clean_sam_mask(
                    full_proxy,
                    (proxy_h, proxy_w),
                    p_inner,
                    dilation_ratio,
                )
                results[tid] = cleaned
            return results
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {}

    def close(self) -> None:
        return None


class MediaPipeFaceSegmenter:
    """Zero-PyTorch 468-point MediaPipe Face Mesh oval contour engine.

    Extremely fast (>100 FPS on CPU) with clean jawline-hugging contours on
    frontal and moderate-angle faces. Extreme profiles or heavy occlusions that
    yield no landmarks fail closed to configured geometric coverage.
    """

    def __init__(self, *, min_detection_confidence: float = 0.35) -> None:
        mp = _mediapipe_imports()
        solutions = getattr(mp, "solutions", None)
        face_mesh_mod = getattr(solutions, "face_mesh", None) if solutions is not None else None
        if face_mesh_mod is None:
            raise FaceSegmenterError(
                "Installed mediapipe package does not expose mp.solutions.face_mesh"
            )
        self._mesh = face_mesh_mod.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=float(min_detection_confidence),
        )
        self.device = "cpu"
        self.model_name = "mediapipe-face-mesh"
        self.last_error: str | None = None

    def segment_frame(
        self,
        frame_bgr: np.ndarray,
        tracks,
        ambiguous_ids: set[int],
        *,
        proxy_shape: tuple[int, int],
        dilation_ratio: float = 0.12,
    ) -> dict[int, np.ndarray | None]:
        """Extract 36-point face-oval polygon masks for all eligible tracks."""
        self.last_error = None
        if not tracks:
            return {}
        try:
            src_h, src_w = frame_bgr.shape[:2]
            proxy_h, proxy_w = proxy_shape
            sx = proxy_w / src_w
            sy = proxy_h / src_h
            results: dict[int, np.ndarray | None] = {}

            for track in tracks:
                tid = track.track_id
                if tid in ambiguous_ids:
                    continue
                ref_box = track.observed_box or track.box
                roi_bounds = _expanded_roi_bounds(ref_box, src_h, src_w, expand=1.6)
                if roi_bounds is None:
                    results[tid] = None
                    continue
                rx1, ry1, rx2, ry2 = roi_bounds
                roi_w, roi_h = rx2 - rx1, ry2 - ry1
                rgb_roi = cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2RGB)
                output = self._mesh.process(rgb_roi)
                face_list = getattr(output, "multi_face_landmarks", None)
                if not face_list:
                    results[tid] = None
                    continue
                landmarks = face_list[0].landmark
                if len(landmarks) <= max(FACE_OVAL_INDICES):
                    results[tid] = None
                    continue
                pts = np.array(
                    [
                        [
                            int(round((rx1 + landmarks[i].x * roi_w) * sx)),
                            int(round((ry1 + landmarks[i].y * roi_h) * sy)),
                        ]
                        for i in FACE_OVAL_INDICES
                    ],
                    dtype=np.int32,
                )
                pts[:, 0] = np.clip(pts[:, 0], 0, proxy_w - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, proxy_h - 1)
                full_proxy = np.zeros((proxy_h, proxy_w), dtype=np.uint8)
                cv2.fillPoly(full_proxy, [pts], 255)
                if not np.any(full_proxy):
                    results[tid] = None
                    continue
                p_inner = tuple(scale_box(ref_box, (src_h, src_w), proxy_shape))
                cleaned, _ = _clean_sam_mask(
                    full_proxy,
                    (proxy_h, proxy_w),
                    p_inner,
                    dilation_ratio,
                )
                results[tid] = cleaned
            return results
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {}

    def close(self) -> None:
        if self._mesh is not None and hasattr(self._mesh, "close"):
            self._mesh.close()
