"""Unit & pipeline tests for optional SCRFD, Face Parsing, and MediaPipe engines."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from blurface.config import AppConfig
from blurface.detector import DetectorError, FaceDetector
from blurface.face_segmenters import (
    FACE_OVAL_INDICES,
    FaceParsingSegmenter,
    FaceSegmenterError,
    MediaPipeFaceSegmenter,
)
from blurface.pipeline import VideoProcessor
from blurface.tracker import SolvedTrackFrame


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def to(self, *_args, **_kwargs):
        return self

    def detach(self):
        return self

    def float(self):
        return self

    def argmax(self, dim=1):
        return _FakeTensor(np.argmax(self.arr, axis=dim))

    def numpy(self):
        return self.arr


class ScrfdDetectorTests(unittest.TestCase):
    def test_scrfd_decodes_multistride_onnx_outputs_with_nms(self):
        # Simulate a 640x640 static ONNX SCRFD model with 6 outputs (3 strides x score+bbox).
        in_h, in_w = 640, 640
        strides = (8, 16, 32)
        outputs = []
        score_arrays = []
        bbox_arrays = []
        for stride in strides:
            fh, fw = in_h // stride, in_w // stride
            n = fh * fw * 2
            score_arrays.append(np.zeros((n, 1), dtype=np.float32))
            bbox_arrays.append(np.zeros((n, 4), dtype=np.float32))
        # Place one strong face detection at stride=16, cell (x=10, y=8), anchor 0:
        # center=(160, 128), deltas=(32, 32, 32, 32) -> box [128, 96, 192, 160] in 640x640.
        s16_idx = (8 * (in_w // 16) + 10) * 2
        score_arrays[1][s16_idx, 0] = 0.92
        bbox_arrays[1][s16_idx] = [2.0, 2.0, 2.0, 2.0]  # * stride 16 = 32px each side
        outputs = [*score_arrays, *bbox_arrays]

        class FakeSession:
            def __init__(self, _path, providers=None):
                self.providers = providers or ["CPUExecutionProvider"]

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [SimpleNamespace(name="input.1", shape=[1, 3, 640, 640])]

            def get_outputs(self):
                return [SimpleNamespace(name=f"out{i}") for i in range(6)]

            def run(self, _out_names, _feed):
                return outputs

        fake_ort = SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            InferenceSession=FakeSession,
        )
        with (
            patch("blurface.detector.resolve_model", return_value="/scrfd_10g.onnx"),
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
        ):
            detector = FaceDetector("scrfd_10g.onnx", backend="scrfd", device="auto")
            self.assertEqual(detector.device, "cuda")
            # 640x640 frame => det_scale == 1.0
            result = detector.detect(np.zeros((640, 640, 3), dtype=np.uint8), conf=0.3)

        self.assertEqual(result.shape, (1, 5))
        np.testing.assert_allclose(result[0, :4], [128.0, 96.0, 192.0, 160.0], atol=1.0)
        self.assertAlmostEqual(float(result[0, 4]), 0.92, places=2)

    def test_scrfd_forwards_allow_download_and_respects_offline(self):
        with patch(
            "blurface.detector.resolve_model",
            side_effect=FileNotFoundError("missing"),
        ) as resolve:
            with self.assertRaisesRegex(DetectorError, "SCRFD ONNX model unavailable"):
                FaceDetector("scrfd_10g_bnkps.onnx", backend="scrfd", allow_download=False)
        resolve.assert_called_once_with("scrfd_10g_bnkps.onnx", allow_download=False)

        with patch(
            "blurface.detector.resolve_model",
            side_effect=FileNotFoundError("missing"),
        ) as resolve_online:
            with self.assertRaisesRegex(DetectorError, "SCRFD ONNX model unavailable"):
                FaceDetector("scrfd_10g_bnkps.onnx", backend="scrfd", allow_download=True)
        resolve_online.assert_called_once_with("scrfd_10g_bnkps.onnx", allow_download=True)

    def test_scrfd_rejects_yunet_12_output_onnx_at_load_time(self):
        class FakeYuNetSession:
            def __init__(self, _path, providers=None):
                self.providers = providers or ["CPUExecutionProvider"]

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [SimpleNamespace(name="input", shape=[1, 3, 640, 640])]

            def get_outputs(self):
                return [SimpleNamespace(name=f"out{i}") for i in range(12)]

        fake_ort = SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider"],
            InferenceSession=FakeYuNetSession,
        )
        with (
            patch(
                "blurface.detector.resolve_model",
                return_value="/models/face_detection_yunet_2023mar.onnx",
            ),
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
        ):
            with self.assertRaisesRegex(DetectorError, "YuNet ONNX"):
                FaceDetector(
                    "face_detection_yunet_2023mar.onnx",
                    backend="scrfd",
                    device="cpu",
                )


class FaceParsingAndMediaPipeTests(unittest.TestCase):
    def test_face_parsing_batches_eligible_tracks_and_excludes_background_and_ambiguous(self):
        seg = FaceParsingSegmenter.__new__(FaceParsingSegmenter)
        seg._torch = SimpleNamespace(
            bfloat16="bf16",
            inference_mode=lambda: nullcontext(),
        )
        seg.device = SimpleNamespace(type="cpu")
        seg.model_name = "jonathandinu/face-parsing"
        seg._face_label_ids = (1, 2, 4, 5)  # skin, nose, l_eye, r_eye
        seg.last_error = None

        batch_sizes = []

        def fake_processor(images, return_tensors="pt"):
            batch_sizes.append(len(images))
            return {"pixel_values": _FakeTensor(np.zeros((len(images), 3, 64, 64)))}

        def fake_model(**kwargs):
            n = kwargs["pixel_values"].arr.shape[0]
            # 3 classes: 0=background, 1=skin (center), 13=hair (top)
            logits = np.zeros((n, 14, 32, 32), dtype=np.float32)
            logits[:, 0, :, :] = 1.0  # background default
            logits[:, 1, 8:24, 8:24] = 5.0  # skin in center
            logits[:, 13, 0:6, :] = 5.0  # hair at top (excluded)
            return SimpleNamespace(logits=_FakeTensor(logits))

        seg._processor = fake_processor
        seg._model = fake_model

        frame = np.zeros((270, 480, 3), dtype=np.uint8)
        t0 = SolvedTrackFrame(0, 0, 0, [100, 80, 180, 160], [100, 80, 180, 160], 0.9, 0.3)
        t1 = SolvedTrackFrame(0, 0, 1, [300, 80, 380, 160], [300, 80, 380, 160], 0.9, 0.3)
        # Mark track 1 as ambiguous -> only track 0 should be parsed.
        masks = seg.segment_frame(
            frame, [t0, t1], ambiguous_ids={1}, proxy_shape=(270, 480), dilation_ratio=0.0
        )
        self.assertEqual(batch_sizes, [1])
        self.assertIn(0, masks)
        self.assertNotIn(1, masks)
        self.assertIsNotNone(masks[0])
        self.assertEqual(masks[0][120, 140], 255)
        self.assertEqual(masks[0][0, 0], 0)

    def test_face_parsing_falls_back_to_segformer_image_processor_on_value_error(self):
        class FakeModel:
            config = SimpleNamespace(id2label={0: "background", 1: "skin", 2: "nose"})

            def to(self, _device):
                return self

            def eval(self):
                return self

            @classmethod
            def from_pretrained(cls, _source, **_kwargs):
                return cls()

        class FakeAutoProcessor:
            @classmethod
            def from_pretrained(cls, _source, **_kwargs):
                raise ValueError("Unrecognized image processor in jonathandinu/face-parsing")

        fallback_calls = []

        class FakeSegformerProcessor:
            @classmethod
            def from_pretrained(cls, source, **_kwargs):
                fallback_calls.append(source)
                return cls()

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            device=lambda name: SimpleNamespace(type=name),
        )
        fake_transformers = SimpleNamespace(
            SegformerImageProcessor=FakeSegformerProcessor,
        )
        with (
            patch(
                "blurface.face_segmenters._face_parsing_imports",
                return_value=(fake_torch, FakeAutoProcessor, FakeModel),
            ),
            patch.dict(sys.modules, {"transformers": fake_transformers}),
        ):
            seg = FaceParsingSegmenter("jonathandinu/face-parsing", device="cpu", offline=False)

        self.assertIsInstance(seg._processor, FakeSegformerProcessor)
        self.assertEqual(fallback_calls, ["jonathandinu/face-parsing"])
        self.assertEqual(seg._face_label_ids, (1, 2))

    def test_mediapipe_face_mesh_builds_oval_polygon_and_fails_closed_when_missing(self):
        class FakeMesh:
            def __init__(self, return_landmarks: bool):
                self.return_landmarks = return_landmarks
                self.closed = False

            def process(self, _rgb):
                if not self.return_landmarks:
                    return SimpleNamespace(multi_face_landmarks=None)
                # Build 468 landmarks arranged in a centered circle inside ROI.
                lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
                count = len(FACE_OVAL_INDICES)
                for k, idx in enumerate(FACE_OVAL_INDICES):
                    angle = 2.0 * np.pi * k / count
                    lms[idx] = SimpleNamespace(
                        x=0.5 + 0.25 * np.cos(angle),
                        y=0.5 + 0.25 * np.sin(angle),
                    )
                return SimpleNamespace(
                    multi_face_landmarks=[SimpleNamespace(landmark=lms)]
                )

            def close(self):
                self.closed = True

        seg = MediaPipeFaceSegmenter.__new__(MediaPipeFaceSegmenter)
        seg._mesh = FakeMesh(return_landmarks=True)
        seg._landmarker = None
        seg._mp = None
        seg.device = "cpu"
        seg.model_name = "mediapipe-face-mesh"
        seg.last_error = None

        frame = np.zeros((270, 480, 3), dtype=np.uint8)
        t0 = SolvedTrackFrame(0, 0, 0, [160, 80, 260, 180], [160, 80, 260, 180], 0.9, 0.3)
        masks = seg.segment_frame(
            frame, [t0], ambiguous_ids=set(), proxy_shape=(270, 480), dilation_ratio=0.0
        )
        self.assertIsNotNone(masks[0])
        self.assertEqual(masks[0][130, 210], 255)
        self.assertEqual(masks[0][10, 10], 0)

        # Missing landmarks => None (pipeline fails closed to geometry).
        seg._mesh = FakeMesh(return_landmarks=False)
        masks_missing = seg.segment_frame(
            frame, [t0], ambiguous_ids=set(), proxy_shape=(270, 480), dilation_ratio=0.0
        )
        self.assertIsNone(masks_missing[0])

    def test_mediapipe_tasks_face_landmarker_v1_api(self):
        lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        count = len(FACE_OVAL_INDICES)
        for k, idx in enumerate(FACE_OVAL_INDICES):
            angle = 2.0 * np.pi * k / count
            lms[idx] = SimpleNamespace(
                x=0.5 + 0.25 * np.cos(angle),
                y=0.5 + 0.25 * np.sin(angle),
            )

        class FakeLandmarker:
            def detect(self, _mp_image):
                return SimpleNamespace(face_landmarks=[lms])

            def close(self):
                return None

        seg = MediaPipeFaceSegmenter.__new__(MediaPipeFaceSegmenter)
        seg._mesh = None
        seg._landmarker = FakeLandmarker()
        seg._mp = SimpleNamespace(
            ImageFormat=SimpleNamespace(SRGB="SRGB"),
            Image=lambda image_format, data: (image_format, data),
        )
        seg.device = "cpu"
        seg.model_name = "mediapipe-face-mesh"
        seg.last_error = None

        frame = np.zeros((270, 480, 3), dtype=np.uint8)
        t0 = SolvedTrackFrame(0, 0, 0, [160, 80, 260, 180], [160, 80, 260, 180], 0.9, 0.3)
        masks = seg.segment_frame(
            frame, [t0], ambiguous_ids=set(), proxy_shape=(270, 480), dilation_ratio=0.0
        )
        self.assertIsNotNone(masks[0])
        self.assertEqual(masks[0][130, 210], 255)

    def test_missing_mediapipe_dependency_raises_diagnostic_error(self):
        with patch(
            "blurface.face_segmenters._mediapipe_imports",
            side_effect=FaceSegmenterError("pip install mediapipe"),
        ):
            with self.assertRaisesRegex(FaceSegmenterError, "mediapipe"):
                MediaPipeFaceSegmenter()

    def test_pipeline_runs_face_parsing_with_offline_bidirectional_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            out = root / "out.mp4"
            writer = cv2.VideoWriter(
                str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180)
            )
            for _ in range(6):
                writer.write(np.full((180, 320, 3), 50, dtype=np.uint8))
            writer.release()

            class FakeDetector:
                def __init__(self, *_args, **_kwargs):
                    self.idx = 0

                def detect(self, _frame, conf=0.2):
                    f = self.idx
                    self.idx += 1
                    if f in (2, 3, 4):
                        return np.array([[100.0, 50.0, 180.0, 130.0, 0.9]])
                    return np.empty((0, 5))

            class FakeFaceParsing:
                def __init__(self, *_args, **_kwargs):
                    self.last_error = None
                    self.calls = 0

                def segment_frame(self, _frame, tracks, _ambiguous, *, proxy_shape, dilation_ratio=0.12):
                    self.calls += 1
                    h, w = proxy_shape
                    res = {}
                    for t in tracks:
                        m = np.zeros((h, w), dtype=np.uint8)
                        m[50:130, 100:180] = 255
                        res[t.track_id] = m
                    return res

                def close(self):
                    return None

            config = AppConfig(
                input=inp,
                output=out,
                overwrite=True,
                mask_engine="face-parsing",
                temporal_stabilization=True,
                backfill_frames=2,
                release_hold_frames=1,
                mask_preview=True,
                use_nvenc=False,
                offline=True,
            )
            with (
                patch("blurface.pipeline.FaceDetector", FakeDetector),
                patch("blurface.pipeline.FaceParsingSegmenter", FakeFaceParsing),
            ):
                VideoProcessor(config).run()

            self.assertTrue(out.is_file())
            cap = cv2.VideoCapture(str(out))
            rendered = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rendered.append(frame)
            cap.release()
            self.assertEqual(len(rendered), 6)
            # Backfilled frame 0 & observed frame 2 & released frame 5 all covered.
            self.assertGreater(int(rendered[0][90, 140, 0]), 180)
            self.assertGreater(int(rendered[2][90, 140, 0]), 180)
            self.assertGreater(int(rendered[5][90, 140, 0]), 180)
