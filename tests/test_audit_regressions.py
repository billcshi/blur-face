"""Regression tests for critical/high findings from the independent codebase audit."""

from __future__ import annotations

from contextlib import nullcontext
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from blurface.cli import parse_args
from blurface.config import AppConfig, ConfigError, ImageBatchConfig
from blurface.detector import FaceDetector
from blurface.image_pipeline import ImageProcessor, _decode_image
from blurface.model_store import resolve_model
from blurface.sam2_segmenter import Sam2VideoSegmenter, _cuda_amp_dtype
from blurface.temporal import scale_box
from blurface.tracker import FaceTracker
from blurface.webui import JobManager, _handler


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def detach(self):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def float(self):
        return self

    def numpy(self):
        return self.arr


class AuditRegressionTests(unittest.TestCase):
    def test_sam2_segment_chunk_does_not_pass_unsupported_show_progress_bar(self):
        seg = Sam2VideoSegmenter.__new__(Sam2VideoSegmenter)
        seg.device = SimpleNamespace(type="cpu")
        seg.last_error = None
        seg.last_rejections = {}
        seg._torch = SimpleNamespace(
            float32="fp32",
            bfloat16="bf16",
            float16="fp16",
            inference_mode=lambda: nullcontext(),
            backends=SimpleNamespace(mkldnn=SimpleNamespace(flags=lambda **_kw: nullcontext())),
        )

        class StrictModel:
            def propagate_in_video_iterator(
                self,
                inference_session,
                start_frame_idx=None,
                max_frame_num_to_track=None,
                reverse=False,
            ):
                # Explicitly omits show_progress_bar to match Transformers API.
                del inference_session, max_frame_num_to_track, reverse
                mask = np.ones((1, 1, 16, 16), dtype=np.float32) * 5.0
                yield SimpleNamespace(
                    frame_idx=int(start_frame_idx or 0),
                    pred_masks=_FakeTensor(mask),
                    object_ids=[0],
                    object_score_logits=_FakeTensor(np.array([5.0], dtype=np.float32)),
                )

        class FakeProcessor:
            def init_video_session(self, **_kwargs):
                return object()

            def add_inputs_to_inference_session(self, **_kwargs):
                return None

            def post_process_masks(self, masks, original_sizes, binarize=False):
                del original_sizes, binarize
                return [masks[0].numpy()]

        seg._model = StrictModel()
        seg._processor = FakeProcessor()
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        out = seg.segment_chunk(
            frames,
            {0: {0: (10, 10, 50, 50)}},
            output_shape=(64, 64),
            need_reverse=False,
        )
        self.assertIsNone(seg.last_error)
        self.assertIn(0, out)
        self.assertIsNotNone(out[0][0])

    def test_cuda_amp_dtype_falls_back_to_float16_when_bf16_unsupported(self):
        fake_torch = SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=SimpleNamespace(is_bf16_supported=lambda: False),
        )
        self.assertEqual(_cuda_amp_dtype(fake_torch), "fp16")

    def test_tracker_preserves_tracks_across_detect_stride_skipped_frames(self):
        tracker = FaceTracker(lost_buffer=10, tentative_buffer=1)
        det = np.array([[100.0, 100.0, 200.0, 200.0, 0.9]], dtype=float)
        r0 = tracker.update(det, frame_h=720, frame_w=1280, threshold=0.3, detection_ran=True)
        self.assertEqual(len(r0), 1)
        tid = r0[0].track_id
        # 4 consecutive skipped frames (equivalent to detect_stride=5)
        for _ in range(4):
            r = tracker.update(
                np.empty((0, 5), dtype=float),
                frame_h=720,
                frame_w=1280,
                threshold=0.3,
                detection_ran=False,
            )
            self.assertEqual(len(r), 1)
            self.assertEqual(r[0].track_id, tid)

    def test_scale_box_never_collapses_tiny_4k_face_to_zero_area(self):
        scaled = scale_box([97, 97, 99, 99], (2160, 3840), (270, 480))
        self.assertGreater(scaled[2] - scaled[0], 0)
        self.assertGreater(scaled[3] - scaled[1], 0)

    def test_cli_defaults_model_per_detector_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            inp.touch()
            cfg_scrfd = parse_args([str(inp), "-o", str(root / "o1.mp4"), "--detector", "scrfd"])
            self.assertEqual(cfg_scrfd.model, "scrfd_10g_bnkps.onnx")
            cfg_yolo = parse_args([str(inp), "-o", str(root / "o2.mp4"), "--detector", "yolo"])
            self.assertEqual(cfg_yolo.model, "yolov11m-face.pt")

    def test_config_rejects_nan_mask_scale_and_invalid_cuda_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            inp.touch()
            with self.assertRaises(ConfigError):
                AppConfig(input=inp, output=root / "o.mp4", mask_scale=float("nan")).validate()
            with self.assertRaises(ConfigError):
                AppConfig(input=inp, output=root / "o.mp4", device="cuda:abc").validate()

    def test_resolve_model_never_auto_downloads_optional_yolo(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                resolve_model(
                    "yolov11m-face.pt",
                    allow_download=True,
                    search_directories=(Path(tmp),),
                )

    def test_scrfd_handles_reordered_outputs_and_rounds_dynamic_size_to_32(self):
        # Strides 8, 16, 32 on 416x416 (rounded up from max_side=400)
        in_w = in_h = 416
        score_arrays = []
        bbox_arrays = []
        for stride in (8, 16, 32):
            n = (in_h // stride) * (in_w // stride) * 2
            score_arrays.append(np.zeros((n, 1), dtype=np.float32))
            bbox_arrays.append(np.zeros((n, 4), dtype=np.float32))
        s16_idx = (5 * (in_w // 16) + 5) * 2
        score_arrays[1][s16_idx, 0] = 0.91
        bbox_arrays[1][s16_idx] = [2.0, 2.0, 2.0, 2.0]
        # Deliberately shuffle output order (as OpenCV DNN can do).
        shuffled = [
            bbox_arrays[2],
            score_arrays[0],
            bbox_arrays[0],
            score_arrays[2],
            score_arrays[1],
            bbox_arrays[1],
        ]

        class FakeDynamicSession:
            def __init__(self, _path, providers=None):
                self.providers = providers or ["CPUExecutionProvider"]

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [SimpleNamespace(name="input.1", shape=[1, 3, "h", "w"])]

            def get_outputs(self):
                return [SimpleNamespace(name=f"out{i}") for i in range(6)]

            def run(self, _out_names, feed):
                blob = feed["input.1"]
                assert blob.shape[2] == 416 and blob.shape[3] == 416
                return shuffled

        fake_ort = SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider"],
            InferenceSession=FakeDynamicSession,
        )
        with (
            patch("blurface.detector.resolve_model", return_value="/scrfd.onnx"),
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
        ):
            det = FaceDetector("scrfd.onnx", backend="scrfd", device="cpu", max_side=400)
            res = det.detect(np.zeros((416, 416, 3), dtype=np.uint8), conf=0.3)
        self.assertEqual(res.shape, (1, 5))

    def test_16bit_rgba_png_is_converted_to_uint8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "img16.png"
            img16 = np.full((32, 32, 4), 32768, dtype=np.uint16)
            ok, enc = cv2.imencode(".png", img16)
            self.assertTrue(ok)
            path.write_bytes(enc.tobytes())
            decoded = _decode_image(path)
            self.assertEqual(decoded.dtype, np.uint8)
            self.assertEqual(decoded.shape, (32, 32, 4))

    def test_image_processor_runs_face_parsing_segmenter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "portrait.png"
            dst = root / "out" / "portrait.png"
            cv2.imwrite(str(src), np.full((120, 120, 3), 80, dtype=np.uint8))

            called = {"count": 0, "closed": False}

            class FakeDet:
                def __init__(self, *_a, **_kw):
                    pass

                def detect(self, _img, conf=0.3):
                    del conf
                    return np.array([[30.0, 30.0, 90.0, 90.0, 0.95]], dtype=float)

            class FakeFaceParser:
                def __init__(self, *_a, **_kw):
                    self.last_error = None

                def segment_frame(self, frame, tracks, ambiguous, *, proxy_shape, dilation_ratio):
                    del frame, ambiguous, dilation_ratio
                    called["count"] += 1
                    m = np.zeros(proxy_shape, dtype=np.uint8)
                    m[30:90, 30:90] = 255
                    return {tracks[0].track_id: m}

                def close(self):
                    called["closed"] = True

            opts = AppConfig(
                input=src,
                output=dst,
                mask_engine="face-parsing",
                overwrite=True,
                offline=True,
            )
            batch = ImageBatchConfig(
                options=opts,
                inputs=(src,),
                outputs=(dst,),
                output_directory=dst.parent,
            ).validate()
            with (
                patch("blurface.image_pipeline.FaceDetector", FakeDet),
                patch("blurface.image_pipeline.FaceParsingSegmenter", FakeFaceParser),
            ):
                ImageProcessor(batch).run()

            self.assertEqual(called["count"], 1)
            self.assertTrue(called["closed"])
            self.assertTrue(dst.is_file())

    def test_webui_post_rejects_non_json_content_type_and_cross_origin(self):
        token = "csrf-test-token"
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(token, JobManager()))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(f"{base}/?token={token}", timeout=2) as page:
                cookie = page.headers["Set-Cookie"].split(";", 1)[0]
            bad_ct = Request(
                f"{base}/api/cancel",
                data=b"{}",
                headers={"Cookie": cookie, "Content-Type": "text/plain"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as err_ct:
                urlopen(bad_ct, timeout=2)
            self.assertEqual(err_ct.exception.code, 403)

            bad_origin = Request(
                f"{base}/api/cancel",
                data=b"{}",
                headers={
                    "Cookie": cookie,
                    "Content-Type": "application/json",
                    "Origin": "http://127.0.0.1:9999",
                },
                method="POST",
            )
            with self.assertRaises(HTTPError) as err_origin:
                urlopen(bad_origin, timeout=2)
            self.assertEqual(err_origin.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
