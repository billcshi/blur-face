import unittest

import numpy as np

from blurface.temporal import (
    BoxGuidedMaskSmoother,
    SceneCutDetector,
    ambiguous_track_ids,
    proxy_shape_for,
    validate_sam_mask,
)
from blurface.tracker import SolvedTrackFrame


class SceneCutAndValidationTests(unittest.TestCase):
    def test_scene_cut_detector_fires_on_abrupt_cut_and_ignores_small_shift(self):
        detector = SceneCutDetector(sensitivity=0.55)
        frame_a = np.full((180, 320, 3), 20, dtype=np.uint8)
        frame_a[40:140, 80:240] = (40, 120, 200)
        frame_a_shifted = np.roll(frame_a, 3, axis=1)
        frame_b = np.full((180, 320, 3), 230, dtype=np.uint8)
        frame_b[20:100, 20:140] = (200, 40, 40)

        self.assertFalse(detector.update(frame_a))
        self.assertFalse(detector.update(frame_a_shifted))
        self.assertTrue(detector.update(frame_b))

    def test_validate_sam_mask_accepts_coherent_face_and_rejects_sliver_and_drift(self):
        box = [100, 80, 200, 180]
        good = np.zeros((270, 480), dtype=np.uint8)
        good[80:180, 100:200] = 255
        self.assertTrue(validate_sam_mask(good, box))

        # Thin eye-strip sliver must be rejected.
        sliver = np.zeros((270, 480), dtype=np.uint8)
        sliver[120:130, 100:200] = 255
        self.assertFalse(validate_sam_mask(sliver, box))

        # Drifted mask outside box must be rejected.
        drifted = np.zeros((270, 480), dtype=np.uint8)
        drifted[10:90, 300:380] = 255
        self.assertFalse(validate_sam_mask(drifted, box))

        # Empty mask must be rejected.
        self.assertFalse(validate_sam_mask(np.zeros((270, 480), dtype=np.uint8), box))

    def test_ambiguous_track_ids_flags_overlapping_faces_only(self):
        t0 = SolvedTrackFrame(0, 0, 0, [100, 100, 200, 200], [100, 100, 200, 200], 0.9, 0.3)
        t1 = SolvedTrackFrame(0, 0, 1, [150, 100, 250, 200], [150, 100, 250, 200], 0.9, 0.3)
        t2 = SolvedTrackFrame(0, 0, 2, [500, 100, 600, 200], [500, 100, 600, 200], 0.9, 0.3)
        self.assertEqual(ambiguous_track_ids([t0, t1, t2]), {0, 1})

    def test_proxy_shape_bounds_longest_side_to_480(self):
        self.assertEqual(proxy_shape_for((2160, 3840)), (270, 480))
        self.assertEqual(proxy_shape_for((1920, 1080)), (480, 270))
        self.assertEqual(proxy_shape_for((240, 320)), (240, 320))


class BoxGuidedMaskSmootherTests(unittest.TestCase):
    def test_missing_sam_mask_blends_from_aligned_history_and_fails_closed(self):
        smoother = BoxGuidedMaskSmoother(
            release_hold_frames=3,
            mask_scale=1.5,
            mask_shape="rectangle",
            segmentation_combine="mask-only",
        )
        src_shape = (270, 480)
        proxy_shape = (270, 480)
        track_f0 = SolvedTrackFrame(0, 0, 1, [100, 100, 160, 160], [100, 100, 160, 160], 0.9, 0.3)
        sam_f0 = np.zeros(proxy_shape, dtype=np.uint8)
        sam_f0[102:158, 102:158] = 255

        out0 = smoother.compose_frame(
            scene_id=0,
            tracks=[track_f0],
            raw_sam_masks={1: sam_f0},
            ambiguous_ids=set(),
            source_shape=src_shape,
            proxy_shape=proxy_shape,
        )
        area0 = np.count_nonzero(out0)
        self.assertGreater(area0, 0)

        # Frame 1..3: SAM missing -> warped mask blends monotonically toward expanded geometry.
        prev_area = area0
        for step in range(1, 4):
            track_f = SolvedTrackFrame(
                step, 0, 1, [100 + step * 4, 100, 160 + step * 4, 160], None, 0.9, 0.3
            )
            out = smoother.compose_frame(
                scene_id=0,
                tracks=[track_f],
                raw_sam_masks={},
                ambiguous_ids=set(),
                source_shape=src_shape,
                proxy_shape=proxy_shape,
            )
            area = np.count_nonzero(out)
            self.assertGreaterEqual(area, prev_area)
            prev_area = area

        # Frame 4: beyond release window -> immediate full expanded geometry (never empty!).
        track_f4 = SolvedTrackFrame(4, 0, 1, [116, 100, 176, 160], None, 0.9, 0.3)
        out4 = smoother.compose_frame(
            scene_id=0,
            tracks=[track_f4],
            raw_sam_masks={},
            ambiguous_ids=set(),
            source_shape=src_shape,
            proxy_shape=proxy_shape,
        )
        self.assertEqual(out4[130, 146], 255)

    def test_scene_cut_clears_history_and_fails_closed_immediately(self):
        smoother = BoxGuidedMaskSmoother(
            release_hold_frames=5,
            mask_scale=1.5,
            mask_shape="rectangle",
            segmentation_combine="mask-only",
        )
        shape = (270, 480)
        track = SolvedTrackFrame(0, 0, 1, [100, 100, 160, 160], [100, 100, 160, 160], 0.9, 0.3)
        sam = np.zeros(shape, dtype=np.uint8)
        sam[102:158, 102:158] = 255
        smoother.compose_frame(
            scene_id=0, tracks=[track], raw_sam_masks={1: sam},
            ambiguous_ids=set(), source_shape=shape, proxy_shape=shape,
        )
        # Scene cut to scene_id=1 with missing SAM: must immediately cover full expanded geometry.
        track_cut = SolvedTrackFrame(1, 1, 1, [100, 100, 160, 160], [100, 100, 160, 160], 0.9, 0.3)
        out = smoother.compose_frame(
            scene_id=1, tracks=[track_cut], raw_sam_masks={},
            ambiguous_ids=set(), source_shape=shape, proxy_shape=shape,
        )
        # Expanded box is [85, 85, 175, 175] -> corner (86, 86) must be covered immediately.
        self.assertEqual(out[86, 86], 255)

    def test_combination_policies_union_intersection_mask_only(self):
        shape = (200, 200)
        track = SolvedTrackFrame(0, 0, 1, [60, 60, 140, 140], [60, 60, 140, 140], 0.9, 0.3)
        # Valid SAM mask that slightly protrudes outside box on the left and leaves one corner uncovered.
        sam = np.zeros(shape, dtype=np.uint8)
        sam[65:135, 50:135] = 255

        for policy, expect_outside, expect_corner in [
            ("union", True, True),
            ("intersection", False, False),
            ("mask-only", True, False),
        ]:
            with self.subTest(policy=policy):
                smoother = BoxGuidedMaskSmoother(
                    release_hold_frames=0,
                    mask_scale=1.5,
                    mask_shape="rectangle",
                    segmentation_combine=policy,
                )
                out = smoother.compose_frame(
                    scene_id=0, tracks=[track], raw_sam_masks={1: sam},
                    ambiguous_ids=set(), source_shape=shape, proxy_shape=shape,
                )
                self.assertEqual(bool(out[100, 52] == 255), expect_outside)
                self.assertEqual(bool(out[61, 61] == 255), expect_corner)
