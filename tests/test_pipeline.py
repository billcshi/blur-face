import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from blurface.config import AppConfig
from blurface.pipeline import VideoProcessor


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def _read_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


class VideoPipelineIntegrationTests(unittest.TestCase):
    def test_single_pass_geometric_masks_face_and_resets_on_scene_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            out = root / "out.mp4"
            # Frames 0..4: dark scene with face; frames 5..8: bright scene cut with NO face.
            frames = []
            for i in range(9):
                if i < 5:
                    f = np.full((180, 320, 3), 25, dtype=np.uint8)
                else:
                    f = np.full((180, 320, 3), 235, dtype=np.uint8)
                frames.append(f)
            _write_synthetic_video(inp, frames)

            class FakeDetector:
                def __init__(self, *_args, **_kwargs):
                    self.calls = 0

                def detect(self, _frame, conf=0.2):
                    idx = self.calls
                    self.calls += 1
                    if idx < 4:
                        return np.array([[100.0, 50.0, 180.0, 130.0, 0.9]])
                    return np.empty((0, 5))

            config = AppConfig(
                input=inp,
                output=out,
                overwrite=True,
                mask_engine="geometric",
                temporal_stabilization=False,
                mask_preview=True,
                use_nvenc=False,
                offline=True,
                lost_buffer=10,
            )
            with patch("blurface.pipeline.FaceDetector", FakeDetector):
                VideoProcessor(config).run()

            self.assertTrue(out.is_file())
            rendered = _read_video_frames(out)
            self.assertEqual(len(rendered), 9)
            # Frame 0..4 should have blue mask at face center (90, 140).
            self.assertGreater(int(rendered[2][90, 140, 0]), 180)
            # Frame 5 (scene cut) must have reset tracker -> completely unmasked (black).
            self.assertLess(int(rendered[5][90, 140, 0]), 30)

    def test_offline_bidirectional_geometric_backfills_and_interpolates_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            out = root / "out.mp4"
            frames = [np.full((180, 320, 3), 40, dtype=np.uint8) for _ in range(12)]
            _write_synthetic_video(inp, frames)

            # Face detected on frames 4, 5, [gap 6,7], 8, 9.
            class FakeDetector:
                def __init__(self, *_args, **_kwargs):
                    self.idx = 0

                def detect(self, _frame, conf=0.2):
                    f = self.idx
                    self.idx += 1
                    if f in (4, 5, 8, 9):
                        return np.array([[110.0, 50.0, 190.0, 130.0, 0.9]])
                    return np.empty((0, 5))

            config = AppConfig(
                input=inp,
                output=out,
                overwrite=True,
                mask_engine="geometric",
                temporal_stabilization=True,
                backfill_frames=3,
                release_hold_frames=2,
                mask_preview=True,
                use_nvenc=False,
                offline=True,
            )
            with patch("blurface.pipeline.FaceDetector", FakeDetector):
                VideoProcessor(config).run()

            rendered = _read_video_frames(out)
            self.assertEqual(len(rendered), 12)
            # Backfilled frames 1..3 covered; frame 0 uncovered.
            self.assertLess(int(rendered[0][90, 150, 0]), 30)
            self.assertGreater(int(rendered[2][90, 150, 0]), 180)
            # Gap frames 6..7 interpolated and covered.
            self.assertGreater(int(rendered[6][90, 150, 0]), 180)
            self.assertGreater(int(rendered[7][90, 150, 0]), 180)
            # Tail release frames 10..11 covered.
            self.assertGreater(int(rendered[10][90, 150, 0]), 180)

    def test_offline_chunked_sam2_splits_on_scene_cuts_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.mp4"
            out = root / "out.mp4"
            frames = []
            for i in range(10):
                val = 30 if i < 5 else 230
                frames.append(np.full((180, 320, 3), val, dtype=np.uint8))
            _write_synthetic_video(inp, frames)

            class FakeDetector:
                def __init__(self, *_args, **_kwargs):
                    self.idx = 0

                def detect(self, _frame, conf=0.2):
                    f = self.idx
                    self.idx += 1
                    if f in (2, 3, 4, 6, 7):
                        return np.array([[100.0, 50.0, 180.0, 130.0, 0.9]])
                    return np.empty((0, 5))

            chunk_lengths = []

            class FakeSam2Video:
                def __init__(self, model, device="auto", offline=False):
                    self.model_name = str(model)
                    self.device = device
                    self.last_error = None

                def segment_chunk(
                    self,
                    frames_bgr,
                    prompts_by_frame,
                    *,
                    output_shape=None,
                    dilation_ratio=0.12,
                    need_reverse=True,
                ):
                    chunk_lengths.append(len(frames_bgr))
                    # Simulate SAM failure on second chunk to verify fail-closed geometry!
                    if len(chunk_lengths) == 2:
                        self.last_error = "RuntimeError: synthetic GPU OOM"
                        return {}
                    h, w = output_shape
                    results = {}
                    for local_idx in range(len(frames_bgr)):
                        mask = np.zeros((h, w), dtype=np.uint8)
                        mask[50:130, 100:180] = 255
                        results[local_idx] = {0: mask}
                    return results

            config = AppConfig(
                input=inp,
                output=out,
                overwrite=True,
                mask_engine="sam2.1",
                temporal_stabilization=True,
                backfill_frames=2,
                release_hold_frames=1,
                segmentation_combine="mask-only",
                mask_preview=True,
                use_nvenc=False,
                offline=True,
            )
            with (
                patch("blurface.pipeline.FaceDetector", FakeDetector),
                patch("blurface.pipeline.Sam2VideoSegmenter", FakeSam2Video),
            ):
                VideoProcessor(config).run()

            # Must split cleanly into 2 chunks at the scene cut (frames 0..4 and 5..9).
            self.assertEqual(chunk_lengths, [5, 5])
            rendered = _read_video_frames(out)
            self.assertEqual(len(rendered), 10)
            # Scene 0 backfilled frame 0..1 & observed frame 2 covered by SAM mask.
            self.assertGreater(int(rendered[2][90, 140, 0]), 180)
            # Scene 1 chunk failed SAM -> MUST fail closed to geometric coverage on frame 6!
            self.assertGreater(int(rendered[6][90, 140, 0]), 180)
