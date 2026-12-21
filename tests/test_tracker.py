import unittest

import numpy as np

from blurface.tracker import FaceTracker, TrackResult, TrajectorySolver


class TrackerPrivacyTests(unittest.TestCase):
    def test_tiny_detection_is_filtered_by_default(self):
        tracker = FaceTracker()
        tracks = tracker.update(np.array([[10, 10, 25, 25, 0.9]]), 1080, 1920)
        self.assertEqual(tracks, [])

    def test_close_up_face_is_not_filtered_by_default(self):
        tracker = FaceTracker()
        tracks = tracker.update(np.array([[100, 10, 900, 1060, 0.9]]), 1080, 1920)
        self.assertEqual(len(tracks), 1)

    def test_single_frame_false_positive_expires_quickly(self):
        tracker = FaceTracker(lost_buffer=30, tentative_buffer=1)
        tracker.update(np.array([[100, 100, 180, 180, 0.8]]), 1080, 1920)
        self.assertEqual(len(tracker.update(np.empty((0, 5)), 1080, 1920)), 1)
        self.assertEqual(len(tracker.update(np.empty((0, 5)), 1080, 1920)), 0)

    def test_confirmed_face_keeps_the_full_lost_buffer(self):
        tracker = FaceTracker(lost_buffer=5)
        box = np.array([[200, 200, 300, 300, 0.9]])
        tracker.update(box, 1080, 1920)
        tracker.update(box, 1080, 1920)
        for _ in range(5):
            tracks = tracker.update(np.empty((0, 5)), 1080, 1920)
            self.assertEqual(len(tracks), 1)
            self.assertTrue(tracks[0].is_predicted)
        self.assertEqual(tracker.update(np.empty((0, 5)), 1080, 1920), [])

    def test_current_detection_has_its_own_coverage_region(self):
        tracker = FaceTracker(smooth=0.3)
        tracker.update(np.array([[100, 100, 200, 200, 0.9]]), 1080, 1920)
        tracks = tracker.update(np.array([[160, 100, 260, 200, 0.9]]), 1080, 1920)
        self.assertEqual(len(tracks), 1)
        self.assertIn([160, 100, 260, 200], tracks[0].coverage_boxes)

    def test_assignment_does_not_depend_on_detection_order(self):
        tracker = FaceTracker()
        tracker.update(
            np.array([[100, 100, 180, 180, 0.9], [400, 100, 480, 180, 0.9]]),
            1080,
            1920,
        )
        tracks = tracker.update(
            np.array([[405, 100, 485, 180, 0.9], [105, 100, 185, 180, 0.9]]),
            1080,
            1920,
        )
        by_id = {t.track_id: t.observed_box for t in tracks}
        self.assertEqual(by_id[0], [105, 100, 185, 180])
        self.assertEqual(by_id[1], [405, 100, 485, 180])

    def test_two_stage_association_sustains_confirmed_track_without_spawning_noise(self):
        tracker = FaceTracker(lost_buffer=5)
        # Establish confirmed track 0 with 2 high-conf detections.
        tracker.update(np.array([[200, 200, 300, 300, 0.9]]), 1080, 1920, threshold=0.3)
        tracker.update(np.array([[205, 200, 305, 300, 0.9]]), 1080, 1920, threshold=0.3)
        # Frame 3: real face drops to low confidence 0.18, plus a distant low-conf false positive.
        tracks = tracker.update(
            np.array([
                [210, 200, 310, 300, 0.18],
                [800, 500, 900, 600, 0.18],
            ]),
            1080,
            1920,
            threshold=0.3,
        )
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 0)
        self.assertFalse(tracks[0].is_predicted)
        self.assertEqual(tracks[0].observed_box, [210, 200, 310, 300])

    def test_kalman_predicts_velocity_and_scale_during_miss(self):
        tracker = FaceTracker(lost_buffer=5, smooth=0.9)
        for i in range(4):
            x = 200 + i * 20
            s = 100 + i * 4
            tracker.update(np.array([[x, 200, x + s, 200 + s, 0.9]]), 1080, 1920)
        tracks = tracker.update(np.empty((0, 5)), 1080, 1920)
        self.assertEqual(len(tracks), 1)
        self.assertTrue(tracks[0].is_predicted)
        # Predicted box should move right past the last observed x=260.
        self.assertGreater(tracks[0].box[0], 265)


class TrajectorySolverTests(unittest.TestCase):
    def test_gap_interpolation_and_bidirectional_backfill_and_release(self):
        # 20 frames in scene 0; face observed at frames 5, 6, 7, [gap 8,9], 10, 11, 12.
        raw = []
        for f in range(20):
            tracks = []
            if f in (5, 6, 7, 10, 11, 12):
                x = 100 + f * 10
                box = [x, 100, x + 80, 180]
                tracks.append(TrackResult(box, 0, 0, False, box, 0.9))
            raw.append((f, 0, tracks, 0.3))

        solver = TrajectorySolver(
            backfill_frames=4, release_hold_frames=3, smooth_alpha=0.8
        )
        solved = solver.solve(raw, (480, 640))
        self.assertEqual(len(solved), 20)
        # Internal gap frames 8 and 9 are interpolated.
        self.assertEqual(len(solved[8]), 1)
        self.assertEqual(len(solved[9]), 1)
        self.assertGreater(solved[8][0].box[0], solved[7][0].box[0])
        self.assertLess(solved[8][0].box[0], solved[10][0].box[0])
        # Head backfill covers frames 1..4 (4 frames before frame 5), not frame 0.
        self.assertEqual(len(solved[0]), 0)
        for f in range(1, 5):
            self.assertEqual(len(solved[f]), 1)
            self.assertTrue(solved[f][0].is_backfilled)
        # Tail release covers frames 13..15 (3 frames after frame 12), not frame 16.
        for f in range(13, 16):
            self.assertEqual(len(solved[f]), 1)
            self.assertTrue(solved[f][0].is_released)
        self.assertEqual(len(solved[16]), 0)

    def test_solver_never_crosses_scene_cuts(self):
        # Scene 0: frames 0..4 (no face); Scene 1: frames 5..9 (face at frames 5..9).
        raw = []
        for f in range(10):
            scene_id = 0 if f < 5 else 1
            tracks = []
            if f >= 5:
                box = [200, 150, 280, 230]
                tracks.append(TrackResult(box, 0, 0, False, box, 0.9))
            raw.append((f, scene_id, tracks, 0.3))

        solver = TrajectorySolver(backfill_frames=5, release_hold_frames=5)
        solved = solver.solve(raw, (480, 640))
        # Backfill must NOT leak into scene 0 (frames 0..4).
        for f in range(5):
            self.assertEqual(solved[f], [])
