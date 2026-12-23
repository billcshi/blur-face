"""Explicitly selected face-detector backends with adaptive scaling and FP16."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np

from .model_store import resolve_model


def _resolve_model(path: str, allow_download: bool = True) -> str:
    """Compatibility wrapper around the shared model store."""
    return resolve_model(path, allow_download=allow_download)


class DetectorError(RuntimeError):
    """Raised when an explicitly selected optional detector is unavailable."""


class _YuNetDetector:
    """Run the MIT-licensed YuNet model through OpenCV DNN."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        allow_download: bool = True,
        max_side: int = 960,
    ):
        del device
        t0 = time.time()
        resolved = _resolve_model(model_path, allow_download=allow_download)
        self.model = cv2.FaceDetectorYN.create(
            resolved,
            "",
            (320, 320),
            score_threshold=0.3,
            nms_threshold=0.3,
            top_k=5000,
        )
        self.device = "cpu"
        self.max_side = int(max_side)
        self._last_input_size: tuple[int, int] | None = None
        load_time = time.time() - t0
        print(f"Loaded OpenCV YuNet {resolved} ({load_time:.1f}s, CPU)")

    def detect(self, frame, conf: float = 0.2):
        """Return (N, 5) rows of [x1,y1,x2,y2,confidence], or empty."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("detector frame must be a BGR image")
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return np.empty((0, 5))

        scale = 1.0
        detect_frame = frame
        if self.max_side > 0 and max(height, width) > self.max_side:
            scale = self.max_side / max(height, width)
            target_w = max(1, int(round(width * scale)))
            target_h = max(1, int(round(height * scale)))
            detect_frame = cv2.resize(
                frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )
            input_size = (target_w, target_h)
        else:
            input_size = (width, height)

        if input_size != self._last_input_size:
            self.model.setInputSize(input_size)
            self._last_input_size = input_size
        self.model.setScoreThreshold(float(conf))
        _retval, faces = self.model.detect(detect_frame)
        if faces is not None and len(faces):
            faces = np.asarray(faces, dtype=float)
            inv = 1.0 / scale
            coordinates = np.empty((len(faces), 4), dtype=float)
            coordinates[:, 0] = faces[:, 0] * inv
            coordinates[:, 1] = faces[:, 1] * inv
            coordinates[:, 2] = (faces[:, 0] + faces[:, 2]) * inv
            coordinates[:, 3] = (faces[:, 1] + faces[:, 3]) * inv
            return np.concatenate((coordinates, faces[:, -1:]), axis=1)
        return np.empty((0, 5))


class _YoloDetector:
    """Run an explicitly installed Ultralytics detector and local weight."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        allow_download: bool = True,
        max_side: int = 960,
    ):
        del allow_download
        t0 = time.time()
        try:
            resolved = _resolve_model(model_path, allow_download=False)
        except FileNotFoundError as exc:
            raise DetectorError(
                f"YOLO model not found locally: {model_path}. "
                "Run install-yolo.bat / ./install-yolo.sh, or select a local "
                ".pt model whose license you accept."
            ) from exc
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError(
                "YOLO support is not installed. Run install-yolo.bat / "
                "./install-yolo.sh and accept the displayed upstream license."
            ) from exc

        self.model = YOLO(resolved)
        self.face_class_ids = self._validate_face_model()
        self.device = self._resolve_device(device)
        self.use_half = self.device.startswith("cuda")
        raw_size = max(320, int(max_side)) if max_side > 0 else 1280
        self.imgsz = ((raw_size + 31) // 32) * 32
        load_time = time.time() - t0
        print(
            f"Loaded optional Ultralytics YOLO {resolved} "
            f"({load_time:.1f}s, {self.device})"
        )

    def _validate_face_model(self) -> list[int]:
        task = str(getattr(self.model, "task", "")).lower()
        if task != "detect":
            raise DetectorError(
                f"YOLO model task must be detect, got {task or 'unknown'}"
            )
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            entries = names.items()
        elif isinstance(names, (list, tuple)):
            entries = enumerate(names)
        else:
            entries = ()
        accepted_names = {"face", "human face", "human-face", "human_face"}
        face_class_ids = [
            int(class_id)
            for class_id, name in entries
            if str(name).strip().lower() in accepted_names
        ]
        if not face_class_ids:
            raise DetectorError(
                "Selected YOLO model has no explicit face class. "
                "Choose a face-detection weight; generic COCO or unrelated "
                "YOLO weights are unsafe for face anonymization."
            )
        return face_class_ids

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "cpu":
            return "cpu"
        try:
            import torch
        except ImportError as exc:
            raise DetectorError(
                "YOLO support requires PyTorch; rerun the optional YOLO installer."
            ) from exc

        if device in {"auto", "cuda"} or device.startswith("cuda:"):
            if torch.cuda.is_available():
                selected = "cuda:0" if device == "auto" else device
                device_index = (
                    int(selected.split(":", 1)[1])
                    if selected.startswith("cuda:")
                    else 0
                )
                print(
                    f"[GPU] {torch.cuda.get_device_name(device_index)} "
                    f"(torch={torch.__version__}, runtime CUDA={torch.version.cuda})"
                )
                return selected
            if device != "auto":
                print("[WARN] Requested CUDA is unavailable; YOLO is using CPU")
            return "cpu"
        if device == "mps":
            available = bool(
                getattr(getattr(torch, "backends", None), "mps", None)
                and torch.backends.mps.is_available()
            )
            if available:
                return "mps"
            print("[WARN] Requested MPS is unavailable; YOLO is using CPU")
            return "cpu"
        return device

    def detect(self, frame, conf: float = 0.2):
        """Return (N, 5) rows of [x1,y1,x2,y2,confidence], or empty."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("detector frame must be a BGR image")
        kwargs = {
            "device": self.device,
            "conf": float(conf),
            "imgsz": self.imgsz,
            "max_det": 1000,
            "classes": self.face_class_ids,
            "verbose": False,
        }
        if self.use_half:
            kwargs["half"] = True
        results = self.model.predict(frame, **kwargs)[0]
        boxes = getattr(results, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            coordinates = boxes.xyxy.cpu().numpy()
            confidence = boxes.conf.cpu().numpy().reshape(-1, 1)
            return np.concatenate((coordinates, confidence), axis=1)
        return np.empty((0, 5))


class _ScrfdDetector:
    """Run an InsightFace SCRFD ONNX model via ONNX Runtime (GPU/CPU) or OpenCV DNN.

    Supports standard 6-output (scores + bboxes) and 9-output (scores + bboxes +
    keypoints) SCRFD exports at strides (8, 16, 32) with 2 anchors per cell.
    Never downloads third-party weights automatically.
    """

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        allow_download: bool = True,
        max_side: int = 640,
    ):
        t0 = time.time()
        try:
            resolved = _resolve_model(model_path, allow_download=allow_download)
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
            hint = (
                "Remove --offline to auto-download scrfd_10g_bnkps.onnx, or place "
                "an SCRFD .onnx model in models/."
                if not allow_download
                else "Place an SCRFD .onnx model (e.g. scrfd_10g_bnkps.onnx) in models/ "
                "or pass its local path with --model."
            )
            raise DetectorError(
                f"SCRFD ONNX model unavailable ({model_path}): {exc}. {hint}"
            ) from exc

        self._session = None
        self._input_name: str | None = None
        self._output_names: list[str] = []
        self._cv_net = None
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._static_size: tuple[int, int] | None = None
        self.max_side = max(320, int(max_side)) if max_side > 0 else 640
        self.nms_threshold = 0.4

        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        if ort is not None:
            providers = self._ort_providers(ort, device)
            self._session = ort.InferenceSession(resolved, providers=providers)
            active = self._session.get_providers()
            self.device = (
                "cuda"
                if "CUDAExecutionProvider" in active
                else "mps"
                if "CoreMLExecutionProvider" in active
                else "cpu"
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            self._output_names = [out.name for out in self._session.get_outputs()]
            shape = inp.shape
            if (
                len(shape) == 4
                and isinstance(shape[2], int)
                and isinstance(shape[3], int)
                and shape[2] > 0
                and shape[3] > 0
            ):
                self._static_size = (int(shape[3]), int(shape[2]))
            backend_label = f"ONNX Runtime ({self.device})"
        else:
            try:
                self._cv_net = cv2.dnn.readNetFromONNX(resolved)
                self._output_names = list(self._cv_net.getUnconnectedOutLayersNames())
            except cv2.error as exc:
                raise DetectorError(
                    f"unable to load SCRFD ONNX model {resolved}: {exc}. "
                    "Install onnxruntime or onnxruntime-gpu for best performance."
                ) from exc
            self.device = "cpu"
            backend_label = "OpenCV DNN (cpu)"

        if len(self._output_names) not in {6, 9}:
            model_file = Path(resolved).name
            hint = (
                " (this looks like a YuNet ONNX weight; switch detector to 'yunet' "
                "or choose an SCRFD ONNX weight such as scrfd_10g_bnkps.onnx)"
                if "yunet" in model_file.lower() or len(self._output_names) == 12
                else ""
            )
            raise DetectorError(
                f"model {model_file!r} has {len(self._output_names)} ONNX outputs "
                f"(SCRFD expects 6 or 9){hint}"
            )

        load_time = time.time() - t0
        print(f"Loaded SCRFD ONNX {resolved} ({load_time:.1f}s, {backend_label})")

    @staticmethod
    def _ort_providers(ort, device: str) -> list:
        available = set(ort.get_available_providers())
        req = str(device).strip().lower()
        providers: list = []
        if req in {"auto", "cuda"} or req.startswith("cuda:"):
            if "CUDAExecutionProvider" in available:
                if req.startswith("cuda:"):
                    try:
                        dev_id = int(req.split(":", 1)[1])
                    except ValueError:
                        dev_id = 0
                    providers.append(("CUDAExecutionProvider", {"device_id": max(0, dev_id)}))
                else:
                    providers.append("CUDAExecutionProvider")
            elif req != "auto":
                print("[WARN] Requested CUDA is unavailable for SCRFD; using CPU")
        if req in {"auto", "mps"} and "CoreMLExecutionProvider" in available:
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def _anchors_for(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        ys, xs = np.mgrid[:feat_h, :feat_w]
        centers = np.stack((xs, ys), axis=-1).reshape(-1, 2).astype(np.float32) * stride
        centers = np.repeat(centers, self._NUM_ANCHORS, axis=0)
        self._anchor_cache[key] = centers
        return centers

    def _input_dimensions(self, width: int, height: int) -> tuple[int, int]:
        if self._static_size is not None:
            return self._static_size
        raw = max(320, min(self.max_side, 640))
        target = ((raw + 31) // 32) * 32
        return target, target

    def detect(self, frame, conf: float = 0.2):
        """Return (N, 5) rows of [x1,y1,x2,y2,confidence], or empty."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("detector frame must be a BGR image")
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return np.empty((0, 5))

        in_w, in_h = self._input_dimensions(width, height)
        im_ratio = height / width
        model_ratio = in_h / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = new_h / height

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(in_w, in_h),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        if self._session is not None:
            outputs = self._session.run(self._output_names, {self._input_name: blob})
        else:
            self._cv_net.setInput(blob)
            outputs = self._cv_net.forward(self._output_names)

        return self._decode_outputs(outputs, in_h, in_w, det_scale, float(conf))

    def _decode_outputs(
        self,
        outputs,
        in_h: int,
        in_w: int,
        det_scale: float,
        conf: float,
    ) -> np.ndarray:
        fmc = len(self._STRIDES)
        if len(outputs) not in {fmc * 2, fmc * 3}:
            raise DetectorError(
                f"unexpected SCRFD ONNX output count: {len(outputs)} (expected 6 or 9)"
            )

        # Match score (last_dim=1) and bbox (last_dim=4) heads by anchor count
        # rather than hardcoded positional indices, because OpenCV DNN's
        # getUnconnectedOutLayersNames() does not guarantee ONNX output order.
        score_by_count: dict[int, np.ndarray] = {}
        bbox_by_count: dict[int, np.ndarray] = {}
        for raw_out in outputs:
            arr = np.asarray(raw_out, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 1:
                score_by_count[arr.shape[0]] = arr
            elif arr.ndim == 2 and arr.shape[1] == 1:
                score_by_count[arr.shape[0]] = arr.reshape(-1)
            elif arr.ndim == 2 and arr.shape[1] == 4:
                bbox_by_count[arr.shape[0]] = arr

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        for stride in self._STRIDES:
            feat_h = in_h // stride
            feat_w = in_w // stride
            anchors = self._anchors_for(feat_h, feat_w, stride)
            expected_n = len(anchors)
            scores = score_by_count.get(expected_n)
            raw_bboxes = bbox_by_count.get(expected_n)
            if scores is None or raw_bboxes is None:
                raise DetectorError(
                    f"SCRFD ONNX outputs do not match expected stride={stride} "
                    f"anchor count {expected_n} for input {in_w}x{in_h}"
                )
            bbox_preds = raw_bboxes * stride
            keep = np.flatnonzero(scores >= conf)
            if not len(keep):
                continue
            selected_anchors = anchors[keep]
            deltas = bbox_preds[keep]
            x1 = (selected_anchors[:, 0] - deltas[:, 0]) / det_scale
            y1 = (selected_anchors[:, 1] - deltas[:, 1]) / det_scale
            x2 = (selected_anchors[:, 0] + deltas[:, 2]) / det_scale
            y2 = (selected_anchors[:, 1] + deltas[:, 3]) / det_scale
            all_boxes.append(np.stack((x1, y1, x2, y2), axis=-1))
            all_scores.append(scores[keep])

        if not all_boxes:
            return np.empty((0, 5))

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        xywh = [
            [float(b[0]), float(b[1]), float(max(0.0, b[2] - b[0])), float(max(0.0, b[3] - b[1]))]
            for b in boxes
        ]
        indices = cv2.dnn.NMSBoxes(
            xywh, scores.tolist(), score_threshold=conf, nms_threshold=self.nms_threshold
        )
        if indices is None or len(indices) == 0:
            return np.empty((0, 5))
        flat = np.asarray(indices).reshape(-1)
        return np.concatenate(
            (boxes[flat].astype(float), scores[flat].reshape(-1, 1).astype(float)),
            axis=1,
        )


class FaceDetector:
    """Dispatch to the detector backend chosen explicitly in configuration."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        allow_download: bool = True,
        backend: str = "yunet",
        max_side: int = 960,
    ):
        implementations = {
            "yunet": _YuNetDetector,
            "yolo": _YoloDetector,
            "scrfd": _ScrfdDetector,
        }
        try:
            implementation = implementations[backend]
        except KeyError as exc:
            raise DetectorError(f"unsupported detector backend: {backend}") from exc
        self._implementation = implementation(
            model_path,
            device=device,
            allow_download=allow_download,
            max_side=max_side,
        )
        self.device = self._implementation.device

    def detect(self, frame, conf: float = 0.2):
        return self._implementation.detect(frame, conf=conf)
