"""End-to-end video processing orchestration.

Supports three clean, fail-closed execution paths:
1. Fast single-pass geometric (default for ``--mask-engine geometric``).
2. Lightweight offline bidirectional geometric (``--mask-engine geometric --temporal-stabilization``).
3. Offline two-pass chunked SAM 2.1 (default for ``--mask-engine sam2.1``),
   solving bidirectional trajectories in Pass 1 and running shared per-chunk
   SAM 2.1 video propagation + box-guided stabilization + per-component fast
   rendering in Pass 2.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

import numpy as np

from .config import AppConfig
from .detector import FaceDetector
from .encoder import FFmpegEncoder
from .profiler import Profiler
from .renderer import (
    HAS_CUDA,
    apply_blur,
    apply_full_mask_effect,
    apply_mask_preview,
    draw_debug_box,
)
from .face_segmenters import FaceParsingSegmenter, MediaPipeFaceSegmenter
from .sam2_segmenter import Sam2VideoSegmenter
from .temporal import (
    BoxGuidedMaskSmoother,
    SAM_CHUNK_CACHE_LIMIT_BYTES,
    SceneCutDetector,
    ambiguous_track_ids,
    proxy_shape_for,
    validate_sam_mask,
)
from .tracker import FaceTracker, SolvedTrackFrame, TrackResult, TrajectorySolver
from .video import VideoInputError, VideoSource

SAM_CHUNK_MAX_FRAMES = 64
SAM_MEMORY_MAX_OBJECTS = 16


def _low_conf_for(threshold: float) -> float:
    """Secondary detection floor for ByteTrack two-stage association."""
    return max(0.08, float(threshold) * 0.45)


def _release_gpu_cache() -> None:
    """Free unused CUDA allocator blocks between offline Pass 1 and Pass 2."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class _AsyncFrameWriter:
    """Background encoder writer overlapping FFmpeg pipe I/O with compute."""

    def __init__(self, encoder: FFmpegEncoder, maxsize: int = 4) -> None:
        self._encoder = encoder
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._loop, name="blurface-writer", daemon=True
        )
        self._thread.start()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    frame = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if frame is None or self._stop.is_set():
                    break
                buf = memoryview(np.ascontiguousarray(frame))
                self._encoder.write(buf)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
        finally:
            self._drain_queue()

    def write(self, frame: np.ndarray) -> None:
        while True:
            if self._error is not None:
                raise self._error
            if self._stop.is_set() or not self._thread.is_alive():
                raise RuntimeError("background video writer stopped unexpectedly")
            try:
                self._queue.put(frame, timeout=0.1)
                return
            except queue.Full:
                continue

    def finish(self) -> None:
        while self._thread.is_alive() and not self._stop.is_set():
            if self._error is not None:
                break
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join(timeout=10.0)
        if self._error is not None:
            raise self._error

    def abort(self) -> None:
        self._stop.set()
        self._drain_queue()
        try:
            self._encoder.abort()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


class VideoProcessor:
    """Own the validated processing lifecycle and all external resources."""

    _sam_mask_matches_track = staticmethod(validate_sam_mask)

    def __init__(self, config: AppConfig):
        self.config = config.validate()
        self.profiler = Profiler()
        self._phase_progress: dict[str, tuple[int, float]] = {}

    def _tracker(self) -> FaceTracker:
        config = self.config
        return FaceTracker(
            lost_buffer=config.lost_buffer,
            smooth=config.smooth,
            min_face_w=config.min_face_size,
            min_face_h=config.min_face_size,
            max_face_h_ratio=config.max_face_height_ratio,
        )

    def _detector(self) -> FaceDetector:
        config = self.config
        return FaceDetector(
            config.model,
            device=config.device,
            allow_download=not config.offline,
            backend=config.detector,
            max_side=config.detect_max_side,
        )

    def _roi_segmenter(self):
        config = self.config
        if config.mask_engine == "face-parsing":
            return FaceParsingSegmenter(
                config.face_parsing_model,
                device=config.device,
                offline=config.offline,
            )
        if config.mask_engine == "mediapipe":
            return MediaPipeFaceSegmenter(offline=config.offline)
        return None

    def run(self) -> None:
        config = self.config
        if config.use_temporal_stabilization and not config.debug:
            if config.mask_engine == "sam2.1":
                self._run_offline_sam2()
            else:
                self._run_offline_geometric()
            return
        self._run_single_pass()

    def _print_header(self) -> None:
        config = self.config
        if config.offline:
            print("Model:   strict offline mode")
        elif config.detector == "yolo":
            print("Model:   local YOLO weight required; no runtime download")
        else:
            print("Model:   local model preferred; a missing model may download now")
        print("Privacy: video frames are processed locally after model initialization")
        print(f"Detector: {config.detector}; model={config.model}")

    # ── Path 1: Fast Single-Pass (default for geometric, or streaming SAM2) ──

    def _run_single_pass(self) -> None:
        config = self.config
        wall_start = time.perf_counter()
        self._print_header()

        with VideoSource(config.input) as source:
            assert source.info is not None
            info = source.info
            detector = self._detector()
            segmenter = None
            roi_segmenter = None
            smoother = None
            proxy_shape = proxy_shape_for((info.height, info.width))
            if not config.debug and config.mask_engine == "sam2.1":
                segmenter = Sam2VideoSegmenter(
                    config.sam2_model,
                    device=config.device,
                    offline=config.offline,
                )
            elif not config.debug and config.mask_engine in {
                "face-parsing",
                "mediapipe",
            }:
                roi_segmenter = self._roi_segmenter()
            if segmenter is not None or roi_segmenter is not None:
                smoother = BoxGuidedMaskSmoother(
                    release_hold_frames=config.release_hold_frames,
                    mask_scale=config.mask_scale,
                    mask_shape=config.mask_shape,
                    segmentation_combine=config.segmentation_combine,
                )
            tracker = self._tracker()
            cut_detector = SceneCutDetector(config.scene_cut_sensitivity)

            with self.profiler.phase("read"):
                read_ok, frame = source.read()
            if not read_ok:
                raise VideoInputError("input opened but did not yield a video frame")

            render_backend = "GPU (OpenCV CUDA)" if HAS_CUDA else "CPU"
            mode = (
                "DEBUG"
                if config.debug
                else "MASK PREVIEW"
                if config.mask_preview
                else "BLUR"
            )
            render_effect = (
                apply_mask_preview if config.mask_preview else apply_blur
            )
            print(f"Render:  {render_backend}")
            print(f"Mode:    {mode}")
            if segmenter is not None:
                print(
                    "Mask:    SAM 2.1 streaming "
                    f"(correction every {config.sam2_refresh_interval} frames)"
                )
            elif roi_segmenter is not None:
                print(
                    f"Mask:    {config.mask_engine} ROI contour "
                    f"(single-pass; combine={config.segmentation_combine})"
                )
            else:
                print(f"Mask:    geometric {config.mask_shape} (single-pass)")

            frame_count = 0
            scene_id = 0
            scene_frame = 0
            last_percent = -1
            warning_count = 0
            prompted_ids: set[int] = set()

            with FFmpegEncoder(
                config.output,
                info.width,
                info.height,
                info.fps,
                config.input,
                use_nvenc=config.use_nvenc,
                overwrite=config.overwrite,
                ffmpeg_exe=config.ffmpeg,
                include_audio=not config.mask_preview,
                temporary_directory=config.job_temp_dir,
            ) as encoder:
                print(f"Encode:  {encoder.codec}")
                writer = _AsyncFrameWriter(encoder)
                try:
                    while True:
                        if cut_detector.update(frame):
                            scene_id += 1
                            scene_frame = 0
                            tracker.reset()
                            prompted_ids.clear()
                            if segmenter is not None:
                                try:
                                    segmenter.reset()
                                except Exception as exc:
                                    if warning_count < 3:
                                        print(
                                            "[WARN] SAM scene reset failed; "
                                            f"using geometric coverage: {exc}"
                                        )
                                    warning_count += 1
                                    segmenter = None
                            if smoother is not None:
                                smoother.reset()

                        threshold = config.threshold_for(frame_count, info.fps)
                        run_detect = (
                            scene_frame == 0
                            or (scene_frame % config.detect_stride == 0)
                        )
                        with self.profiler.phase("detect"):
                            boxes = (
                                detector.detect(frame, conf=_low_conf_for(threshold))
                                if run_detect
                                else np.empty((0, 5), dtype=float)
                            )

                        with self.profiler.phase("track"):
                            tracks = tracker.update(
                                boxes,
                                frame_h=info.height,
                                frame_w=info.width,
                                threshold=threshold,
                                detection_ran=run_detect,
                            )

                        with self.profiler.phase("render"):
                            if config.debug:
                                for track in tracks:
                                    draw_debug_box(
                                        frame,
                                        track.box,
                                        track.track_id,
                                        is_predicted=track.is_predicted,
                                        confidence=track.confidence,
                                    )
                            elif (segmenter is not None or roi_segmenter is not None) and smoother is not None:
                                seg_source = frame.copy() if config.mask_preview else frame
                                if config.mask_preview:
                                    frame[:] = 0
                                ambiguous = ambiguous_track_ids(tracks)
                                if segmenter is not None:
                                    unprompted = any(
                                        t.track_id not in ambiguous
                                        and t.track_id not in prompted_ids
                                        for t in tracks
                                    )
                                    need_prompt = (
                                        scene_frame < 3
                                        or scene_frame % config.sam2_refresh_interval == 0
                                        or getattr(segmenter, "needs_reseed", False)
                                        or unprompted
                                    )
                                    prompts = (
                                        {
                                            t.track_id: tuple(t.observed_box or t.box)
                                            for t in tracks
                                            if t.track_id not in ambiguous
                                        }
                                        if need_prompt
                                        else {}
                                    )
                                    if prompts:
                                        prompted_ids.update(prompts)
                                    if len(tracks) > SAM_MEMORY_MAX_OBJECTS:
                                        raw_masks: dict[int, np.ndarray | None] = {}
                                    else:
                                        raw_masks = segmenter.track_frame(
                                            seg_source,
                                            prompts,
                                            config.sam_mask_expansion,
                                            "mask-only",
                                            output_shape=proxy_shape,
                                        )
                                        if segmenter.last_error and warning_count < 3:
                                            print(
                                                "[WARN] SAM 2 tracking failed; "
                                                f"using geometric coverage: {segmenter.last_error}"
                                            )
                                            warning_count += 1
                                else:
                                    raw_masks = roi_segmenter.segment_frame(
                                        seg_source,
                                        tracks,
                                        ambiguous,
                                        proxy_shape=proxy_shape,
                                        dilation_ratio=config.sam_mask_expansion,
                                    )
                                    if roi_segmenter.last_error and warning_count < 3:
                                        print(
                                            f"[WARN] {config.mask_engine} failed; "
                                            f"using geometric coverage: {roi_segmenter.last_error}"
                                        )
                                        warning_count += 1
                                final_mask = smoother.compose_frame(
                                    scene_id=scene_id,
                                    tracks=tracks,
                                    raw_sam_masks=raw_masks,
                                    ambiguous_ids=ambiguous,
                                    source_shape=(info.height, info.width),
                                    proxy_shape=proxy_shape,
                                )
                                if tracks:
                                    kernel = max(
                                        config.blur_kernel_for_frame(
                                            t.confidence, threshold, frame.shape[:2]
                                        )
                                        for t in tracks
                                    )
                                    apply_full_mask_effect(
                                        frame,
                                        final_mask,
                                        kernel,
                                        mask_preview=config.mask_preview,
                                    )
                            else:
                                if config.mask_preview:
                                    frame[:] = 0
                                for track in tracks:
                                    kernel = config.blur_kernel_for_frame(
                                        track.confidence, threshold, frame.shape[:2]
                                    )
                                    for coverage_box in track.coverage_boxes:
                                        render_effect(
                                            frame,
                                            coverage_box,
                                            kernel,
                                            mask_scale=config.mask_scale,
                                            mask_shape=config.mask_shape,
                                        )

                        with self.profiler.phase("write"):
                            writer.write(frame)

                        frame_count += 1
                        scene_frame += 1
                        self._show_progress(
                            frame_count,
                            info.total_frames,
                            wall_start,
                            tracker.active_count,
                            tracker.predicted_count,
                            threshold,
                            last_percent,
                        )
                        if info.total_frames:
                            percent = min(100, 100 * frame_count // info.total_frames)
                            if percent % 5 == 0:
                                last_percent = percent

                        with self.profiler.phase("read"):
                            read_ok, frame = source.read()
                        if not read_ok:
                            break
                except BaseException:
                    writer.abort()
                    raise
                else:
                    writer.finish()
                finally:
                    if roi_segmenter is not None:
                        roi_segmenter.close()

        self._print_summary(frame_count, wall_start)

    # ── Shared Pass 1: Fast Trajectory Scan + Offline Bidirectional Solver ──

    def _scan_and_solve_trajectories(
        self,
        source: VideoSource,
        detector: FaceDetector,
        *,
        progress_end: int = 35,
        overall_started_at: float,
    ) -> tuple[list[list[SolvedTrackFrame]], list[int], dict[str, int]]:
        assert source.info is not None
        info = source.info
        config = self.config
        tracker = self._tracker()
        cut_detector = SceneCutDetector(config.scene_cut_sensitivity)

        raw_observations: list[tuple[int, int, list[TrackResult], float]] = []
        frame_scenes: list[int] = []
        scene_id = 0
        scene_frame = 0
        frame_index = 0
        stats = {"scene_cuts": 0, "detections": 0, "max_concurrent": 0}
        scan_started = time.perf_counter()

        while True:
            with self.profiler.phase("read"):
                ok, frame = source.read()
            if not ok:
                break
            if cut_detector.update(frame):
                scene_id += 1
                scene_frame = 0
                stats["scene_cuts"] += 1
                tracker.reset()
                print(f"  scene cut at frame {frame_index}; tracker reset")
            threshold = config.threshold_for(frame_index, info.fps)
            run_detect = (
                scene_frame == 0 or (scene_frame % config.detect_stride == 0)
            )
            with self.profiler.phase("detect"):
                boxes = (
                    detector.detect(frame, conf=_low_conf_for(threshold))
                    if run_detect
                    else np.empty((0, 5), dtype=float)
                )
            stats["detections"] += len(boxes)
            with self.profiler.phase("track"):
                tracks = tracker.update(
                    boxes,
                    frame_h=info.height,
                    frame_w=info.width,
                    threshold=threshold,
                    detection_ran=run_detect,
                )
            stats["max_concurrent"] = max(stats["max_concurrent"], len(tracks))
            raw_observations.append((frame_index, scene_id, tracks, threshold))
            frame_scenes.append(scene_id)
            frame_index += 1
            scene_frame += 1
            self._show_analysis_progress(
                frame_index,
                info.total_frames,
                "scan",
                overall_start=0,
                overall_end=progress_end,
                started_at=scan_started,
                overall_started_at=overall_started_at,
                details=lambda: f"active={len(tracks)} scenes={scene_id + 1}",
            )

        if frame_index == 0:
            raise VideoInputError("input opened but did not yield a video frame")

        solver = TrajectorySolver(
            backfill_frames=config.backfill_frames,
            release_hold_frames=config.release_hold_frames,
            max_gap_interpolate=max(30, config.lost_buffer),
            smooth_alpha=max(0.35, min(0.95, config.smooth)),
        )
        with self.profiler.phase("solve"):
            solved = solver.solve(raw_observations, (info.height, info.width))
        return solved, frame_scenes, stats

    # ── Path 2: Lightweight Offline Bidirectional Geometric / ROI Engine ──

    def _run_offline_geometric(self) -> None:
        config = self.config
        wall_start = time.perf_counter()
        self._print_header()
        print(
            "Temporal: lightweight offline bidirectional trajectory "
            f"(backfill={config.backfill_frames}, "
            f"release-hold={config.release_hold_frames})"
        )
        roi_segmenter = self._roi_segmenter()
        if roi_segmenter is not None:
            print(
                f"Mask:    {config.mask_engine} ROI contour; "
                f"combine={config.segmentation_combine}; failures=geometric"
            )
        else:
            print(f"Mask:    geometric {config.mask_shape}")

        try:
            with VideoSource(config.input) as source:
                assert source.info is not None
                info = source.info
                detector = self._detector()
                solved, frame_scenes, scan_stats = self._scan_and_solve_trajectories(
                    source,
                    detector,
                    progress_end=45,
                    overall_started_at=wall_start,
                )
            del detector
            _release_gpu_cache()

            frame_count = len(solved)
            print(
                f"Trajectory summary: frames={frame_count}, "
                f"scenes={scan_stats['scene_cuts'] + 1}, "
                f"max_concurrent={scan_stats['max_concurrent']}"
            )

            proxy_shape = proxy_shape_for((info.height, info.width))
            smoother = (
                BoxGuidedMaskSmoother(
                    release_hold_frames=config.release_hold_frames,
                    mask_scale=config.mask_scale,
                    mask_shape=config.mask_shape,
                    segmentation_combine=config.segmentation_combine,
                )
                if roi_segmenter is not None
                else None
            )
            warning_count = 0
            render_effect = apply_mask_preview if config.mask_preview else apply_blur
            render_started = time.perf_counter()
            with VideoSource(config.input) as source:
                with FFmpegEncoder(
                    config.output,
                    info.width,
                    info.height,
                    info.fps,
                    config.input,
                    use_nvenc=config.use_nvenc,
                    overwrite=config.overwrite,
                    ffmpeg_exe=config.ffmpeg,
                    include_audio=not config.mask_preview,
                    temporary_directory=config.job_temp_dir,
                ) as encoder:
                    render_backend = "GPU (OpenCV CUDA)" if HAS_CUDA else "CPU"
                    print(f"Render:  {render_backend}; encode={encoder.codec}")
                    writer = _AsyncFrameWriter(encoder)
                    try:
                        for frame_index in range(frame_count):
                            with self.profiler.phase("read"):
                                ok, frame = source.read()
                            if not ok:
                                raise VideoInputError(
                                    "input ended before the analyzed frame count"
                                )
                            tracks = solved[frame_index]
                            with self.profiler.phase("render"):
                                if roi_segmenter is not None and smoother is not None:
                                    seg_source = frame.copy() if config.mask_preview else frame
                                    if config.mask_preview:
                                        frame[:] = 0
                                    ambiguous = ambiguous_track_ids(tracks)
                                    raw_masks = roi_segmenter.segment_frame(
                                        seg_source,
                                        tracks,
                                        ambiguous,
                                        proxy_shape=proxy_shape,
                                        dilation_ratio=config.sam_mask_expansion,
                                    )
                                    if roi_segmenter.last_error and warning_count < 3:
                                        print(
                                            f"[WARN] {config.mask_engine} failed; "
                                            f"using geometric coverage: {roi_segmenter.last_error}"
                                        )
                                        warning_count += 1
                                    final_mask = smoother.compose_frame(
                                        scene_id=frame_scenes[frame_index],
                                        tracks=tracks,
                                        raw_sam_masks=raw_masks,
                                        ambiguous_ids=ambiguous,
                                        source_shape=(info.height, info.width),
                                        proxy_shape=proxy_shape,
                                    )
                                    if tracks:
                                        kernel = max(
                                            config.blur_kernel_for_frame(
                                                t.confidence,
                                                t.threshold,
                                                frame.shape[:2],
                                            )
                                            for t in tracks
                                        )
                                        apply_full_mask_effect(
                                            frame,
                                            final_mask,
                                            kernel,
                                            mask_preview=config.mask_preview,
                                        )
                                else:
                                    if config.mask_preview:
                                        frame[:] = 0
                                    for track in tracks:
                                        kernel = config.blur_kernel_for_frame(
                                            track.confidence,
                                            track.threshold,
                                            frame.shape[:2],
                                        )
                                        for coverage_box in track.coverage_boxes:
                                            render_effect(
                                                frame,
                                                coverage_box,
                                                kernel,
                                                mask_scale=config.mask_scale,
                                                mask_shape=config.mask_shape,
                                            )
                            with self.profiler.phase("write"):
                                writer.write(frame)
                            self._show_analysis_progress(
                                frame_index + 1,
                                frame_count,
                                "render",
                                overall_start=45,
                                overall_end=100,
                                started_at=render_started,
                                overall_started_at=wall_start,
                            )
                    except BaseException:
                        writer.abort()
                        raise
                    else:
                        writer.finish()
        finally:
            if roi_segmenter is not None:
                roi_segmenter.close()

        self._print_summary(frame_count, wall_start)

    # ── Path 3: Offline Two-Pass Chunked SAM 2.1 (GPU-optimized) ──

    def _run_offline_sam2(self) -> None:
        config = self.config
        wall_start = time.perf_counter()
        self._print_header()
        print(
            "Temporal: offline two-pass chunked SAM 2.1 "
            f"(backfill={config.backfill_frames}, "
            f"release-hold={config.release_hold_frames})"
        )
        print(
            f"Mask:    {config.mask_engine}; "
            f"combine={config.segmentation_combine}; "
            "failures=geometric"
        )

        with VideoSource(config.input) as source:
            assert source.info is not None
            info = source.info
            duration = info.total_frames / info.fps if info.total_frames else None
            print(
                f"Video:   {info.width}x{info.height} @ {info.fps:.3f} fps; "
                f"frames={info.total_frames or 'unknown'}"
                + (f"; duration={duration:.1f}s" if duration is not None else "")
            )
            init_started = time.perf_counter()
            detector = self._detector()
            segmenter = Sam2VideoSegmenter(
                config.sam2_model,
                device=config.device,
                offline=config.offline,
            )
            init_seconds = time.perf_counter() - init_started
            print(
                f"SAM:     model={getattr(segmenter, 'model_name', config.sam2_model)}; "
                f"device={getattr(segmenter, 'device', config.device)}; "
                f"initialization={init_seconds:.1f}s"
            )

            # Pass 1: Fast scan + bidirectional trajectory solve.
            scan_started = time.perf_counter()
            solved, frame_scenes, scan_stats = self._scan_and_solve_trajectories(
                source,
                detector,
                progress_end=25,
                overall_started_at=wall_start,
            )
            scan_seconds = time.perf_counter() - scan_started
        del detector
        _release_gpu_cache()

        frame_count = len(solved)
        proxy_shape = proxy_shape_for((info.height, info.width))
        frame_bytes = max(1, info.height * info.width * 3)
        max_chunk_frames = max(
            1,
            min(SAM_CHUNK_MAX_FRAMES, SAM_CHUNK_CACHE_LIMIT_BYTES // frame_bytes),
        )
        print(
            f"Trajectory summary: frames={frame_count}, "
            f"scenes={scan_stats['scene_cuts'] + 1}, "
            f"max_concurrent={scan_stats['max_concurrent']}, "
            f"chunk_size={max_chunk_frames}"
        )

        smoother = BoxGuidedMaskSmoother(
            release_hold_frames=config.release_hold_frames,
            mask_scale=config.mask_scale,
            mask_shape=config.mask_shape,
            segmentation_combine=config.segmentation_combine,
        )
        warning_count = 0
        sam_chunks_run = 0
        sam_chunks_skipped = 0
        sam_started = time.perf_counter()

        # Pass 2: Stream single-scene chunks through shared SAM 2.1 session -> render -> encode.
        with VideoSource(config.input) as source:
            with FFmpegEncoder(
                config.output,
                info.width,
                info.height,
                info.fps,
                config.input,
                use_nvenc=config.use_nvenc,
                overwrite=config.overwrite,
                ffmpeg_exe=config.ffmpeg,
                include_audio=not config.mask_preview,
                temporary_directory=config.job_temp_dir,
            ) as encoder:
                render_backend = "GPU (OpenCV CUDA)" if HAS_CUDA else "CPU"
                print(f"Render:  {render_backend}; encode={encoder.codec}")
                writer = _AsyncFrameWriter(encoder)
                try:
                    cursor = 0
                    while cursor < frame_count:
                        chunk_scene = frame_scenes[cursor]
                        chunk_end = cursor
                        while (
                            chunk_end < frame_count
                            and chunk_end - cursor < max_chunk_frames
                            and frame_scenes[chunk_end] == chunk_scene
                        ):
                            chunk_end += 1
                        chunk_len = chunk_end - cursor

                        chunk_frames: list[np.ndarray] = []
                        with self.profiler.phase("read"):
                            for _ in range(chunk_len):
                                ok, frame = source.read()
                                if not ok:
                                    raise VideoInputError(
                                        "input ended before the analyzed frame count"
                                    )
                                chunk_frames.append(frame)

                        chunk_tracks = solved[cursor:chunk_end]
                        ambiguous_per_local = [
                            ambiguous_track_ids(ft) for ft in chunk_tracks
                        ]
                        unique_ids = {
                            t.track_id for ft in chunk_tracks for t in ft
                        }

                        chunk_sam_masks: dict[int, dict[int, np.ndarray | None]] = {}
                        if not unique_ids:
                            sam_chunks_skipped += 1
                        elif len(unique_ids) > SAM_MEMORY_MAX_OBJECTS:
                            sam_chunks_skipped += 1
                        else:
                            prompts_by_frame = self._build_chunk_prompts(
                                chunk_tracks,
                                ambiguous_per_local,
                                config.sam2_refresh_interval,
                            )
                            if prompts_by_frame:
                                sam_chunks_run += 1
                                with self.profiler.phase("sam"):
                                    chunk_sam_masks = segmenter.segment_chunk(
                                        chunk_frames,
                                        prompts_by_frame,
                                        output_shape=proxy_shape,
                                        dilation_ratio=config.sam_mask_expansion,
                                        need_reverse=config.backfill_frames > 0,
                                    )
                                if segmenter.last_error and warning_count < 3:
                                    print(
                                        "[WARN] SAM 2 chunk failed; "
                                        f"using geometric coverage: {segmenter.last_error}"
                                    )
                                    warning_count += 1
                            else:
                                sam_chunks_skipped += 1

                        for local_idx in range(chunk_len):
                            frame = chunk_frames[local_idx]
                            tracks = chunk_tracks[local_idx]
                            with self.profiler.phase("render"):
                                if config.mask_preview:
                                    frame[:] = 0
                                final_mask = smoother.compose_frame(
                                    scene_id=chunk_scene,
                                    tracks=tracks,
                                    raw_sam_masks=chunk_sam_masks.get(local_idx, {}),
                                    ambiguous_ids=ambiguous_per_local[local_idx],
                                    source_shape=(info.height, info.width),
                                    proxy_shape=proxy_shape,
                                )
                                if tracks:
                                    kernel = max(
                                        config.blur_kernel_for_frame(
                                            t.confidence,
                                            t.threshold,
                                            frame.shape[:2],
                                        )
                                        for t in tracks
                                    )
                                    apply_full_mask_effect(
                                        frame,
                                        final_mask,
                                        kernel,
                                        mask_preview=config.mask_preview,
                                    )
                            with self.profiler.phase("write"):
                                writer.write(frame)
                            self._show_analysis_progress(
                                cursor + local_idx + 1,
                                frame_count,
                                "sam-render",
                                overall_start=25,
                                overall_end=100,
                                started_at=sam_started,
                                overall_started_at=wall_start,
                            )

                        # Release chunk frames immediately to keep RAM bounded.
                        chunk_frames.clear()
                        cursor = chunk_end
                except BaseException:
                    writer.abort()
                    raise
                else:
                    writer.finish()

        sam_seconds = time.perf_counter() - sam_started
        print(
            f"Phase timing: initialize={init_seconds:.1f}s, "
            f"scan={scan_seconds:.1f}s, "
            f"sam+render={sam_seconds:.1f}s "
            f"(sam_chunks={sam_chunks_run}, skipped={sam_chunks_skipped})"
        )
        self._print_summary(frame_count, wall_start)

    @staticmethod
    def _build_chunk_prompts(
        chunk_tracks: list[list[SolvedTrackFrame]],
        ambiguous_per_local: list[set[int]],
        refresh_interval: int,
    ) -> dict[int, dict[int, tuple[int, int, int, int]]]:
        """Select clean keyframe box prompts per track inside one scene chunk.

        Never seeds ambiguous crossing track IDs into SAM memory.
        """
        prompts_by_frame: dict[int, dict[int, tuple[int, int, int, int]]] = {}
        last_prompted: dict[int, int] = {}
        for local_idx, (tracks, ambiguous) in enumerate(
            zip(chunk_tracks, ambiguous_per_local)
        ):
            for track in tracks:
                tid = track.track_id
                if tid in ambiguous:
                    continue
                prev_idx = last_prompted.get(tid)
                # Prefer prompting on real observations; fall back to solved box
                # if a track has no observed frame yet at chunk start.
                if prev_idx is None:
                    if track.observed_box is not None or local_idx == 0:
                        box = tuple(track.observed_box or track.box)
                        prompts_by_frame.setdefault(local_idx, {})[tid] = box
                        last_prompted[tid] = local_idx
                elif (
                    track.observed_box is not None
                    and local_idx - prev_idx >= refresh_interval
                ):
                    prompts_by_frame.setdefault(local_idx, {})[tid] = tuple(
                        track.observed_box
                    )
                    last_prompted[tid] = local_idx
        return prompts_by_frame

    def _print_summary(self, frame_count: int, wall_start: float) -> None:
        total_wall = max(1e-6, time.perf_counter() - wall_start)
        print(f"\nDone -> {self.config.output}")
        print(
            f"Frames: {frame_count} | elapsed: {total_wall:.1f}s | "
            f"average: {frame_count / total_wall:.1f}fps"
        )
        summary = self.profiler.summary(frame_count, total_wall)
        if self.config.profile and summary:
            print(summary)

    def _show_analysis_progress(
        self,
        current: int,
        total: int | None,
        phase: str,
        *,
        overall_start: int,
        overall_end: int,
        started_at: float | None = None,
        overall_started_at: float | None = None,
        rate_label: str = "fps",
        details: Any = None,
    ) -> None:
        now = time.perf_counter()
        if total:
            phase_fraction = min(1.0, max(0.0, current / total))
            overall_value = overall_start + (
                phase_fraction * (overall_end - overall_start)
            )
            overall_percent = min(100, int(overall_value))
            bucket = min(50, int(overall_value // 2))
            previous = self._phase_progress.get(phase)
            if (
                previous is not None
                and bucket <= previous[0]
                and current < total
                and now - previous[1] < 10.0
            ):
                return
            self._phase_progress[phase] = (bucket, now)
            line = f"  {current}/{total} ({overall_percent}%) phase={phase}"
        else:
            previous = self._phase_progress.get(phase)
            if (
                current % 100
                and previous is not None
                and now - previous[1] < 10.0
            ):
                return
            self._phase_progress[phase] = (current // 100, now)
            line = f"  {current} frames phase={phase}"

        if started_at is not None:
            elapsed = max(0.0, now - started_at)
            speed = current / elapsed if elapsed else 0.0
            line += f" {speed:.1f}{rate_label}"
        if total and overall_started_at is not None and overall_value > 0:
            overall_elapsed = max(0.0, now - overall_started_at)
            overall_fraction = min(1.0, overall_value / 100.0)
            total_eta = (
                overall_elapsed * (1.0 - overall_fraction) / overall_fraction
            )
            line += f" total-ETA {total_eta:.0f}s"
        if details is not None:
            extra = details() if callable(details) else str(details)
            if extra:
                line += f" {extra}"
        print(line)

    @staticmethod
    def _show_progress(
        frame_count: int,
        total_frames: int | None,
        wall_start: float,
        tracks: int,
        predicted: int,
        threshold: float,
        last_percent: int,
    ) -> None:
        elapsed = time.perf_counter() - wall_start
        speed = frame_count / elapsed if elapsed else 0.0
        if total_frames:
            percent = min(100, 100 * frame_count // total_frames)
            if percent == last_percent or percent % 5:
                return
            remaining = max(0, total_frames - frame_count)
            eta = remaining / speed if speed else 0
            print(
                f"  {frame_count}/{total_frames} ({percent}%) "
                f"{speed:.1f}fps ETA {eta:.0f}s "
                f"tracks={tracks} predicted={predicted} threshold={threshold:.2f}"
            )
        elif frame_count % 100 == 0:
            print(
                f"  {frame_count} frames {speed:.1f}fps "
                f"tracks={tracks} predicted={predicted} threshold={threshold:.2f}"
            )
