"""Optional SAM 2.1 image and chunked bidirectional video segmentation."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SAM_SESSION_MEMORY_LIMIT_BYTES = 512 * 1024**2
SAM_MIN_OBJECT_LOGIT = 0.5
SAM_MIN_IMAGE_SCORE = 0.5
_EXPECTED_IMAGE_CONFIG_WARNING = " ".join((
    "You are using a model of type `sam2_video` to instantiate a model of "
    "type `sam2`. This may be expected if you are loading a checkpoint that "
    "shares a subset of the architecture (e.g., loading a `sam2_video` "
    "checkpoint into `Sam2Model`), but is otherwise not supported and can "
    "yield errors. Please verify that the checkpoint is compatible with the "
    "model you are instantiating."
).split())


class Sam2Error(RuntimeError):
    """Raised when optional SAM 2.1 support cannot be initialized."""


def _imports():
    try:
        import torch
        from transformers import Sam2Model, Sam2Processor
    except (ImportError, OSError) as exc:
        raise Sam2Error(
            "SAM 2.1 support is not installed; run install-sam2.bat "
            "(Windows) or ./install-sam2.sh"
        ) from exc
    return torch, Sam2Model, Sam2Processor


def _video_imports():
    try:
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
    except (ImportError, OSError) as exc:
        raise Sam2Error(
            "SAM 2 video support requires Transformers 5.14 or newer; "
            "run install-sam2.bat (Windows) or ./install-sam2.sh"
        ) from exc
    return torch, Sam2VideoModel, Sam2VideoProcessor


def _load_pretrained(component: Any, source: str, offline: bool):
    """Prefer a complete local HF snapshot, downloading only when absent."""
    options = {"local_files_only": True, "trust_remote_code": False}
    if offline or Path(source).exists():
        return component.from_pretrained(source, **options)
    try:
        return component.from_pretrained(source, **options)
    except Exception as exc:
        if not _is_hf_cache_miss(exc):
            raise
        return component.from_pretrained(
            source,
            local_files_only=False,
            trust_remote_code=False,
        )


_HF_CACHE_MISS_PHRASES = (
    "can't load",
    "cannot load",
    "local_files_only",
    "not found in the local cache",
    "is not a local folder",
    "does not appear to have a file named",
    "we couldn't connect to",
)


def _is_hf_cache_miss(exc: BaseException) -> bool:
    """Recognize the Hub's explicit local-snapshot miss without hiding damage."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in {
            "IncompleteSnapshotError",
            "LocalEntryNotFoundError",
        }:
            return True
        if isinstance(current, OSError):
            message = str(current).lower()
            if any(phrase in message for phrase in _HF_CACHE_MISS_PHRASES):
                return True
        current = current.__cause__ or current.__context__
    return False


class _ExpectedImageConfigWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = " ".join(record.getMessage().split())
        return not (
            record.levelno == logging.WARNING
            and message == _EXPECTED_IMAGE_CONFIG_WARNING
        )


@contextmanager
def _suppress_expected_image_config_warning():
    """Hide the documented video-checkpoint/image-subset compatibility warning."""
    logger = logging.getLogger("transformers.configuration_utils")
    warning_filter = _ExpectedImageConfigWarningFilter()
    logger.addFilter(warning_filter)
    try:
        yield
    finally:
        logger.removeFilter(warning_filter)


def _cuda_amp_dtype(torch: Any):
    is_bf16 = getattr(getattr(torch, "cuda", None), "is_bf16_supported", None)
    if callable(is_bf16):
        try:
            if is_bf16():
                return torch.bfloat16
        except Exception:
            pass
    return getattr(torch, "float16", getattr(torch, "float32", None))


def _device(
    torch: Any,
    requested: str,
    *,
    error_cls: type[Exception] = Sam2Error,
    engine_label: str = "SAM 2.1",
):
    value = str(requested).strip().lower()
    if value in {"", "auto"}:
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif value == "cuda":
        value = "cuda:0"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise error_cls(
            f"{engine_label} requested {requested!r}, but CUDA is unavailable"
        )
    if value == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise error_cls(
                f"{engine_label} requested {requested!r}, but MPS is unavailable"
            )
    try:
        return torch.device(value)
    except (RuntimeError, ValueError) as exc:
        raise error_cls(f"invalid {engine_label} device: {requested!r}") from exc


def _clean_sam_mask(
    predicted: np.ndarray,
    output_shape: tuple[int, int],
    inner: tuple[int, int, int, int],
    dilation_ratio: float = 0.12,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Clean and dilate a SAM mask at the target (typically proxy) resolution."""
    height, width = output_shape
    if height <= 0 or width <= 0:
        raise ValueError("output shape must be positive")
    mask = np.asarray(predicted)
    if mask.ndim != 2:
        raise ValueError("SAM 2.1 mask must be two-dimensional")
    if not np.isfinite(mask).all():
        raise ValueError("SAM 2.1 mask must contain finite values")
    if not np.isfinite(dilation_ratio) or not 0 <= dilation_ratio <= 0.5:
        raise ValueError("dilation ratio must be between 0 and 0.5")
    binary = (mask > 0).astype(np.uint8) * 255
    if binary.shape != (height, width):
        mask = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        mask = binary

    ix1, iy1, ix2, iy2 = (int(value) for value in inner)
    ix1, ix2 = sorted((max(0, ix1), min(width, ix2)))
    iy1, iy2 = sorted((max(0, iy1), min(height, iy2)))
    face_size = max(1, min(max(1, ix2 - ix1), max(1, iy2 - iy1)))

    close_size = max(3, round(face_size * 0.04) | 1)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_size, close_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    dilation = round(face_size * dilation_ratio)
    if dilation > 0:
        kernel_size = dilation * 2 + 1
        dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.dilate(mask, dilation_kernel)
    return mask, (ix1, iy1, ix2, iy2)


def build_safe_sam_mask(
    predicted: np.ndarray,
    output_shape: tuple[int, int],
    inner: tuple[int, int, int, int],
    dilation_ratio: float = 0.12,
    combine: str = "union",
) -> np.ndarray:
    """Clean a SAM mask and combine it with the detector box."""
    if combine not in {"union", "intersection"}:
        raise ValueError("combine must be union or intersection")
    mask, (ix1, iy1, ix2, iy2) = _clean_sam_mask(
        predicted,
        output_shape,
        inner,
        dilation_ratio,
    )

    if combine == "union" and ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = 255
    elif combine == "intersection":
        core = np.zeros_like(mask)
        if ix2 > ix1 and iy2 > iy1:
            core[iy1:iy2, ix1:ix2] = 255
        mask = cv2.bitwise_and(mask, core)
    return np.ascontiguousarray(mask, dtype=np.uint8)


class Sam2Segmenter:
    """Use a Transformers SAM 2.1 model with a detector-box prompt (still images)."""

    def __init__(
        self,
        model: str | Path,
        device: str = "auto",
        offline: bool = False,
    ) -> None:
        self._torch, model_class, processor_class = _imports()
        self.device = _device(self._torch, device)
        self.model_name = str(model)
        if not self.model_name.strip():
            raise Sam2Error("SAM 2.1 model cannot be empty")
        source = (
            str(Path(self.model_name).expanduser().resolve())
            if Path(self.model_name).expanduser().exists()
            else self.model_name
        )
        try:
            self._processor = _load_pretrained(processor_class, source, offline)
            with _suppress_expected_image_config_warning():
                self._model = (
                    _load_pretrained(model_class, source, offline)
                    .to(self.device)
                    .eval()
                )
        except Exception as exc:
            mode = " from the local cache" if offline else ""
            raise Sam2Error(
                f"unable to load SAM 2.1 model {self.model_name!r}{mode}: {exc}"
            ) from exc
        self.last_error: str | None = None

    def _predict(
        self,
        roi_bgr: np.ndarray,
        inner: tuple[int, int, int, int],
    ) -> np.ndarray:
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        box = [[list(float(value) for value in inner)]]
        inputs = self._processor(
            images=rgb,
            input_boxes=box,
            return_tensors="pt",
        ).to(self.device)
        autocast = (
            self._torch.autocast("cuda", dtype=_cuda_amp_dtype(self._torch))
            if self.device.type == "cuda"
            else nullcontext()
        )
        backend_context = (
            self._torch.backends.mkldnn.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        with self._torch.inference_mode(), autocast, backend_context:
            outputs = self._model(**inputs, multimask_output=True)
        masks = self._processor.post_process_masks(
            outputs.pred_masks.detach().to("cpu").float(),
            inputs["original_sizes"].detach().to("cpu"),
        )[0]
        masks_array = np.asarray(masks, dtype=np.float32)
        while masks_array.ndim > 3 and masks_array.shape[0] == 1:
            masks_array = masks_array[0]
        if masks_array.ndim == 2:
            masks_array = masks_array[np.newaxis, :, :]
        if masks_array.ndim != 3:
            raise ValueError(f"unexpected SAM 2.1 mask shape: {masks_array.shape}")
        scores = (
            outputs.iou_scores.detach()
            .to("cpu")
            .float()
            .numpy()
            .reshape(-1)
        )
        if (
            not scores.size
            or scores.size != masks_array.shape[0]
            or not np.isfinite(scores).all()
            or float(np.max(scores)) < SAM_MIN_IMAGE_SCORE
        ):
            raise ValueError(
                "SAM 2.1 image mask scores are missing, mismatched, non-finite, or low"
            )
        index = int(np.argmax(scores))
        selected = masks_array[index]
        if selected.shape != roi_bgr.shape[:2]:
            raise ValueError(
                "SAM 2.1 post-processed image mask shape "
                f"{selected.shape} does not match ROI shape {roi_bgr.shape[:2]}"
            )
        return selected

    def build_contour(
        self,
        roi_bgr: np.ndarray,
        inner: tuple[int, int, int, int],
        dilation_ratio: float = 0.12,
    ) -> np.ndarray | None:
        """Return a cleaned image contour, or ``None`` for geometric fallback."""
        self.last_error = None
        try:
            if (
                not isinstance(roi_bgr, np.ndarray)
                or roi_bgr.ndim != 3
                or roi_bgr.shape[2] != 3
                or roi_bgr.size == 0
            ):
                raise ValueError("ROI must be a non-empty BGR image")
            predicted = self._predict(roi_bgr, inner)
            mask, _clipped_inner = _clean_sam_mask(
                predicted,
                roi_bgr.shape[:2],
                inner,
                dilation_ratio,
            )
            return mask
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def build_mask(
        self,
        roi_bgr: np.ndarray,
        inner: tuple[int, int, int, int],
        dilation_ratio: float = 0.12,
        combine: str = "union",
    ) -> np.ndarray | None:
        """Return the compatible union/intersection mask contract."""
        if combine not in {"union", "intersection"}:
            self.last_error = "ValueError: combine must be union or intersection"
            return None
        contour = self.build_contour(roi_bgr, inner, dilation_ratio)
        if contour is None:
            return None
        ix1, iy1, ix2, iy2 = (int(value) for value in inner)
        height, width = contour.shape
        ix1, ix2 = sorted((max(0, ix1), min(width, ix2)))
        iy1, iy2 = sorted((max(0, iy1), min(height, iy2)))
        if combine == "union" and ix2 > ix1 and iy2 > iy1:
            contour[iy1:iy2, ix1:ix2] = 255
        elif combine == "intersection":
            core = np.zeros_like(contour)
            if ix2 > ix1 and iy2 > iy1:
                core[iy1:iy2, ix1:ix2] = 255
            contour = cv2.bitwise_and(contour, core)
        return np.ascontiguousarray(contour, dtype=np.uint8)


class Sam2VideoSegmenter:
    """GPU-friendly SAM 2.1 video segmenter supporting chunked bidirectional & streaming modes."""

    def __init__(
        self,
        model: str | Path,
        device: str = "auto",
        offline: bool = False,
    ) -> None:
        self._torch, model_class, processor_class = _video_imports()
        self.device = _device(self._torch, device)
        self.model_name = str(model)
        if not self.model_name.strip():
            raise Sam2Error("SAM 2.1 model cannot be empty")
        source_path = Path(self.model_name).expanduser()
        source = (
            str(source_path.resolve())
            if source_path.exists()
            else self.model_name
        )
        try:
            self._processor = _load_pretrained(processor_class, source, offline)
            self._model = (
                _load_pretrained(model_class, source, offline)
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            mode = " from the local cache" if offline else ""
            raise Sam2Error(
                f"unable to load SAM 2.1 video model "
                f"{self.model_name!r}{mode}: {exc}"
            ) from exc
        self._session = None
        self._frame_index = 0
        self._needs_reseed = False
        self.last_error: str | None = None
        self.last_rejections: dict[int, str] = {}

    def reset(self) -> None:
        """Start a fresh streaming session and discard stale object memory."""
        dtype = (
            _cuda_amp_dtype(self._torch)
            if self.device.type == "cuda"
            else self._torch.float32
        )
        self._session = self._processor.init_video_session(
            inference_device=self.device,
            inference_state_device=self.device,
            processing_device=self.device,
            video_storage_device="cpu",
            max_vision_features_cache_size=1,
            dtype=dtype,
        )
        self._frame_index = 0
        self._needs_reseed = False

    @property
    def frame_count(self) -> int:
        return self._frame_index

    @property
    def object_count(self) -> int:
        return self._session.get_obj_num() if self._session is not None else 0

    @property
    def object_ids(self) -> frozenset[int]:
        values = (
            getattr(self._session, "obj_ids", ())
            if self._session is not None
            else ()
        )
        return frozenset(int(value) for value in values)

    @property
    def needs_reseed(self) -> bool:
        return self._needs_reseed

    @staticmethod
    def _retained_tensor_bytes(value: Any, seen: set[int]) -> int:
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        if hasattr(value, "numel") and hasattr(value, "element_size"):
            try:
                return int(value.numel()) * int(value.element_size())
            except (TypeError, RuntimeError):
                return 0
        if isinstance(value, dict):
            return sum(
                Sam2VideoSegmenter._retained_tensor_bytes(item, seen)
                for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return sum(
                Sam2VideoSegmenter._retained_tensor_bytes(item, seen)
                for item in value
            )
        return 0

    def retained_session_bytes(self) -> int:
        if self._session is None:
            return 0
        seen: set[int] = set()
        values = (
            getattr(self._session, "processed_frames", None),
            getattr(self._session, "output_dict_per_obj", None),
            getattr(self._session, "point_inputs_per_obj", None),
            getattr(self._session, "mask_inputs_per_obj", None),
            getattr(getattr(self._session, "cache", None), "_vision_features", None),
        )
        return sum(self._retained_tensor_bytes(value, seen) for value in values)

    def _discard_oversized_session(self) -> None:
        if self.retained_session_bytes() <= SAM_SESSION_MEMORY_LIMIT_BYTES:
            return
        self.reset()
        self._needs_reseed = True

    @staticmethod
    def _clean_mask_at_shape(
        predicted: np.ndarray,
        target_shape: tuple[int, int],
        box: tuple[int, int, int, int] | None,
        dilation_ratio: float,
    ) -> np.ndarray:
        """Clean and dilate a SAM mask directly at target_shape (proxy resolution)."""
        height, width = target_shape
        if box is None:
            foreground = np.asarray(predicted) > 0
            rows, columns = np.nonzero(foreground)
            if not len(rows):
                return np.zeros((height, width), dtype=np.uint8)
            ph, pw = predicted.shape[:2]
            inner = (
                int(round(int(columns.min()) * width / pw)),
                int(round(int(rows.min()) * height / ph)),
                int(round((int(columns.max()) + 1) * width / pw)),
                int(round((int(rows.max()) + 1) * height / ph)),
            )
        else:
            inner = box
        mask, _bounds = _clean_sam_mask(
            predicted,
            (height, width),
            inner,
            dilation_ratio,
        )
        return np.ascontiguousarray(mask, dtype=np.uint8)

    @staticmethod
    def _normalise_mask_batch(masks: Any) -> np.ndarray:
        values = (
            masks.detach().to("cpu").float().numpy()
            if hasattr(masks, "detach")
            else np.asarray(masks, dtype=np.float32)
        )
        while values.ndim > 3 and values.shape[0] == 1:
            values = values[0]
        if values.ndim == 4 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim == 2:
            values = values[None]
        if values.ndim != 3:
            raise ValueError(f"unexpected SAM 2 video mask shape: {values.shape}")
        return values

    @staticmethod
    def _score_rejection(scores: np.ndarray, index: int) -> str | None:
        if index < 0 or index >= len(scores):
            return "missing_object_score"
        try:
            score = float(scores[index])
        except (TypeError, ValueError, OverflowError):
            return "invalid_object_score"
        if not np.isfinite(score):
            return "invalid_object_score"
        if score < SAM_MIN_OBJECT_LOGIT:
            return "low_object_score"
        return None

    def _inference_contexts(self):
        autocast = (
            self._torch.autocast("cuda", dtype=_cuda_amp_dtype(self._torch))
            if self.device.type == "cuda"
            else nullcontext()
        )
        backend_context = (
            self._torch.backends.mkldnn.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        return autocast, backend_context

    def segment_chunk(
        self,
        frames_bgr: list[np.ndarray],
        prompts_by_frame: dict[int, dict[int, tuple[int, int, int, int]]],
        *,
        output_shape: tuple[int, int] | None = None,
        dilation_ratio: float = 0.12,
        need_reverse: bool = True,
    ) -> dict[int, dict[int, np.ndarray | None]]:
        """Run ONE shared SAM 2.1 video session over a single-scene chunk.

        Encodes each frame once for all faces in the chunk, runs forward
        propagation from the earliest prompted frame, and (when any face first
        appears mid-chunk) runs a single reverse pass on the same session to
        backfill earlier frames without re-encoding the chunk per face.
        """
        self.last_error = None
        self.last_rejections = {}
        if not frames_bgr or not prompts_by_frame:
            return {}
        try:
            src_h, src_w = frames_bgr[0].shape[:2]
            target_h, target_w = output_shape if output_shape is not None else (src_h, src_w)
            rgb_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]
            dtype = (
                _cuda_amp_dtype(self._torch)
                if self.device.type == "cuda"
                else self._torch.float32
            )
            session = self._processor.init_video_session(
                video=rgb_frames,
                inference_device=self.device,
                inference_state_device=self.device,
                processing_device=self.device,
                video_storage_device="cpu",
                max_vision_features_cache_size=len(rgb_frames),
                dtype=dtype,
            )
            # Register all keyframe prompts grouped by local frame index.
            first_prompt_per_obj: dict[int, int] = {}
            for local_idx in sorted(prompts_by_frame):
                frame_prompts = prompts_by_frame[local_idx]
                if not frame_prompts:
                    continue
                obj_ids = list(frame_prompts)
                boxes = [[list(frame_prompts[oid]) for oid in obj_ids]]
                self._processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=int(local_idx),
                    obj_ids=obj_ids,
                    input_boxes=boxes,
                    original_size=(src_h, src_w),
                )
                for oid in obj_ids:
                    if oid not in first_prompt_per_obj:
                        first_prompt_per_obj[oid] = int(local_idx)

            if not first_prompt_per_obj:
                return {}

            results: dict[int, dict[int, np.ndarray | None]] = {}
            autocast, backend_context = self._inference_contexts()

            def _collect(output, *, only_missing: bool = False) -> None:
                f_idx = int(output.frame_idx)
                masks = self._processor.post_process_masks(
                    [output.pred_masks.detach().to("cpu").float()],
                    original_sizes=[[target_h, target_w]],
                    binarize=False,
                )[0]
                values = self._normalise_mask_batch(masks)
                out_ids = [int(v) for v in output.object_ids]
                if len(out_ids) != len(values):
                    raise ValueError("SAM 2 video mask/object_id count mismatch")
                scores = (
                    output.object_score_logits.detach()
                    .to("cpu")
                    .float()
                    .numpy()
                    .reshape(-1)
                )
                bucket = results.setdefault(f_idx, {})
                for idx, oid in enumerate(out_ids):
                    if only_missing and oid in bucket and bucket[oid] is not None:
                        continue
                    rejection = self._score_rejection(scores, idx)
                    if rejection is not None:
                        self.last_rejections[oid] = rejection
                        bucket.setdefault(oid, None)
                        continue
                    scaled_prompt = None
                    raw_prompt = prompts_by_frame.get(f_idx, {}).get(oid)
                    if raw_prompt is not None:
                        scaled_prompt = (
                            int(round(raw_prompt[0] * target_w / src_w)),
                            int(round(raw_prompt[1] * target_h / src_h)),
                            int(round(raw_prompt[2] * target_w / src_w)),
                            int(round(raw_prompt[3] * target_h / src_h)),
                        )
                    bucket[oid] = self._clean_mask_at_shape(
                        values[idx],
                        (target_h, target_w),
                        scaled_prompt,
                        dilation_ratio,
                    )

            earliest = min(first_prompt_per_obj.values())
            with self._torch.inference_mode(), autocast, backend_context:
                fwd_outputs = self._model.propagate_in_video_iterator(
                    inference_session=session,
                    start_frame_idx=earliest,
                    max_frame_num_to_track=len(frames_bgr) - earliest,
                    reverse=False,
                )
                for output in fwd_outputs:
                    _collect(output, only_missing=False)

                # If any face first appeared after frame 0 of this chunk, run one
                # reverse pass on the same session to backfill earlier frames.
                latest_first = max(first_prompt_per_obj.values())
                if need_reverse and latest_first > 0:
                    rev_outputs = self._model.propagate_in_video_iterator(
                        inference_session=session,
                        start_frame_idx=latest_first,
                        max_frame_num_to_track=latest_first + 1,
                        reverse=True,
                    )
                    for output in rev_outputs:
                        _collect(output, only_missing=True)

            return results
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {}

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        prompts: dict[int, tuple[int, int, int, int]] | None = None,
        dilation_ratio: float = 0.12,
        combine: str = "mask-only",
        *,
        output_shape: tuple[int, int] | None = None,
    ) -> dict[int, np.ndarray | None]:
        """Stream one frame through SAM 2.1 (used when temporal stabilization is off)."""
        del combine  # pipeline owns union/intersection combination policy
        self.last_error = None
        self.last_rejections = {}
        prompts = prompts or {}
        try:
            if (
                not isinstance(frame_bgr, np.ndarray)
                or frame_bgr.ndim != 3
                or frame_bgr.shape[2] != 3
                or frame_bgr.size == 0
            ):
                raise ValueError("frame must be a non-empty BGR image")
            if self._session is None:
                self.reset()
            if not prompts and self._session.get_obj_num() == 0:
                return {}

            height, width = frame_bgr.shape[:2]
            target_h, target_w = output_shape if output_shape is not None else (height, width)
            if prompts:
                object_ids = list(prompts)
                boxes = [[list(prompts[obj_id]) for obj_id in object_ids]]
                self._processor.add_inputs_to_inference_session(
                    inference_session=self._session,
                    frame_idx=self._frame_index,
                    obj_ids=object_ids,
                    input_boxes=boxes,
                    original_size=(height, width),
                )

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            inputs = self._processor(
                images=rgb,
                device=self.device,
                return_tensors="pt",
            )
            autocast, backend_context = self._inference_contexts()
            with self._torch.inference_mode(), autocast, backend_context:
                output = self._model(
                    inference_session=self._session,
                    frame=inputs.pixel_values[0],
                    frame_idx=self._frame_index,
                )
            masks = self._processor.post_process_masks(
                [output.pred_masks.detach().to("cpu").float()],
                original_sizes=[[target_h, target_w]],
                binarize=False,
            )[0]
            masks_array = self._normalise_mask_batch(masks)
            object_ids = list(output.object_ids)
            if len(object_ids) != len(masks_array):
                raise ValueError(
                    "SAM 2 video returned a different number of masks than object IDs"
                )
            scores = (
                output.object_score_logits.detach()
                .to("cpu")
                .float()
                .numpy()
                .reshape(-1)
            )
            results: dict[int, np.ndarray | None] = {}
            for index, obj_id in enumerate(object_ids):
                numeric_id = int(obj_id)
                rejection = self._score_rejection(scores, index)
                if rejection is not None:
                    self.last_rejections[numeric_id] = rejection
                    results[numeric_id] = None
                    continue
                raw_prompt = prompts.get(numeric_id)
                scaled_prompt = (
                    (
                        int(round(raw_prompt[0] * target_w / width)),
                        int(round(raw_prompt[1] * target_h / height)),
                        int(round(raw_prompt[2] * target_w / width)),
                        int(round(raw_prompt[3] * target_h / height)),
                    )
                    if raw_prompt is not None
                    else None
                )
                results[numeric_id] = self._clean_mask_at_shape(
                    masks_array[index],
                    (target_h, target_w),
                    scaled_prompt,
                    dilation_ratio,
                )
            self._frame_index += 1
            self._discard_oversized_session()
            return results
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                self.reset()
            except Exception:
                self._session = None
            self._needs_reseed = True
            return {obj_id: None for obj_id in prompts}
