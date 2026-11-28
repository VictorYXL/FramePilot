import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from yolo_rule_teacher import (
    BODY_POINT_FRACTION, ContinuousFireGate, FIRE_ALIGNMENT_TOLERANCE_PX,
    HIGH_CONFIDENCE_THRESHOLD, LowConfidenceTargetGate, PersonBox, SearchSweep,
    aim_within_fire_tolerance,
    filter_detections, horizontal_calibration_matches, nearest_target,
    grab_nonempty_frame, proportional_delta, select_target_candidate,
)
from windows_io import EmptyCaptureError


class DetectionRuleTests(unittest.TestCase):
    def test_head_point_uses_upper_twelve_percent_of_person_box(self):
        box = PersonBox(100, 200, 140, 300, .8)
        self.assertAlmostEqual(box.aim_point[0], 119.2)
        self.assertEqual(box.aim_point[1], 212)

    def test_body_point_targets_upper_torso(self):
        box = PersonBox(100, 200, 140, 300, .8)
        self.assertEqual(box.aim_point_at(BODY_POINT_FRACTION), (120, 234))

    def test_filter_rejects_large_hand_like_box(self):
        bots = [PersonBox(900, 400, 940, 520, .8)]
        hand = PersonBox(100, 700, 500, 1000, .9)
        self.assertEqual(filter_detections(bots + [hand], 1920, 1080), bots)

    def test_filter_rejects_top_hud_person_detection(self):
        bot = PersonBox(816, 528, 856, 620, .03)
        hud = PersonBox(711, 30, 748, 72, .16)
        self.assertEqual(filter_detections([bot, hud], 1920, 1080), [bot])

    def test_nearest_target_is_selected_again_from_each_current_frame(self):
        first_frame_nearest = PersonBox(920, 400, 960, 520, .7)
        next_frame_nearest = PersonBox(940, 400, 980, 520, .7)
        crosshair = (960, 540)
        self.assertEqual(
            nearest_target(
                [PersonBox(800, 400, 840, 520, .9), first_frame_nearest],
                crosshair, .34, .5
            ),
            first_frame_nearest,
        )
        self.assertEqual(
            nearest_target(
                [PersonBox(1100, 400, 1140, 520, .9), next_frame_nearest],
                crosshair, .34, .5
            ),
            next_frame_nearest,
        )
        self.assertIsNone(nearest_target([], crosshair, .34, .5))

    def test_candidate_selection_prefers_nearest_primary_box_regardless_of_confidence(self):
        crosshair = (960, 540)
        near_low = PersonBox(940, 400, 980, 520, .2)
        farther_high = PersonBox(800, 400, 840, 520, HIGH_CONFIDENCE_THRESHOLD)
        target, pool, source = select_target_candidate(
            [near_low, farther_high], [], [],
            crosshair, .34, .5,
        )
        self.assertEqual(target, near_low)
        self.assertEqual(pool, [near_low, farther_high])
        self.assertEqual(source, "primary_640")

    def test_fallback_does_not_override_an_eligible_primary_candidate(self):
        crosshair = (960, 540)
        nearest_primary = PersonBox(940, 450, 980, 570, .2)
        fallback_target = PersonBox(950, 450, 990, 570, .8)
        target, pool, source = select_target_candidate(
            [nearest_primary], [], [fallback_target], crosshair, .34, .5
        )
        self.assertEqual(target, nearest_primary)
        self.assertEqual(pool, [nearest_primary])
        self.assertEqual(source, "primary_640")

    def test_fallback_is_used_only_when_primary_has_no_eligible_candidates(self):
        crosshair = (960, 540)
        fallback_target = PersonBox(940, 400, 980, 520, .08)
        target, pool, source = select_target_candidate(
            [], [], [fallback_target], crosshair, .34, .5
        )
        self.assertEqual(target, fallback_target)
        self.assertEqual(pool, [fallback_target])
        self.assertEqual(source, "fallback_960")

    def test_low_confidence_640_rescue_can_replace_a_distant_primary_box(self):
        crosshair = (960, 540)
        distant_primary = PersonBox(1200, 400, 1240, 520, .3)
        near_rescue = PersonBox(940, 400, 980, 520, .04)
        target, pool, source = select_target_candidate(
            [distant_primary], [near_rescue], [],
            crosshair, .34, .5,
        )
        self.assertEqual(target, near_rescue)
        self.assertEqual(pool, [distant_primary, near_rescue])
        self.assertEqual(source, "rescue_640_low_confidence")


class LowConfidenceTargetGateTests(unittest.TestCase):
    def test_requires_two_matching_frames_then_accepts_fresh_nearest_candidates(self):
        gate = LowConfidenceTargetGate()
        first = PersonBox(900, 400, 940, 520, .2)
        moved = PersonBox(920, 400, 960, 520, .18)
        self.assertEqual(gate.observe(first), (None, "confirming"))
        self.assertEqual(gate.observe(moved), (moved, "confirmed"))

        next_frame_nearest = PersonBox(1000, 400, 1040, 520, .16)
        self.assertEqual(
            gate.observe(next_frame_nearest), (next_frame_nearest, "confirmed")
        )

    def test_requires_confirmation_again_after_detection_source_changes(self):
        gate = LowConfidenceTargetGate()
        target = PersonBox(900, 400, 940, 520, .2)
        self.assertEqual(gate.observe(target, source="rescue_640"), (None, "confirming"))
        self.assertEqual(gate.observe(target, source="rescue_640"), (target, "confirmed"))
        switched_source = PersonBox(905, 400, 945, 520, .18)
        self.assertEqual(
            gate.observe(switched_source, source="fallback_960"),
            (None, "confirming"),
        )
        self.assertEqual(
            gate.observe(switched_source, source="fallback_960"),
            (switched_source, "confirmed"),
        )

    def test_releases_confirmation_after_two_missing_frames(self):
        gate = LowConfidenceTargetGate()
        target = PersonBox(900, 400, 940, 520, .2)
        gate.observe(target)
        gate.observe(target)
        gate.observe(None)
        gate.observe(None)
        self.assertFalse(gate.active)
        self.assertEqual(gate.observe(target), (None, "confirming"))


class FireAlignmentTests(unittest.TestCase):
    def test_fire_waits_until_both_axis_errors_are_within_tolerance(self):
        tolerance = FIRE_ALIGNMENT_TOLERANCE_PX
        self.assertTrue(aim_within_fire_tolerance(tolerance, -tolerance))
        self.assertFalse(aim_within_fire_tolerance(tolerance + 1, 0))
        self.assertFalse(aim_within_fire_tolerance(None, 0))


class HorizontalControlTests(unittest.TestCase):
    def test_horizontal_calibration_allows_one_pixel_capture_height_variation(self):
        self.assertTrue(horizontal_calibration_matches((1920, 1079)))
        self.assertTrue(horizontal_calibration_matches((1920, 1080)))
        self.assertFalse(horizontal_calibration_matches((1919, 1080)))
        self.assertFalse(horizontal_calibration_matches((1920, 1078)))

    def test_deadband_sign_and_limit(self):
        self.assertEqual(proportional_delta(5, 1.156), 0)
        self.assertGreater(proportional_delta(100, 1.156), 0)
        self.assertLess(proportional_delta(-100, 1.156), 0)
        self.assertEqual(proportional_delta(10000, 1.156), 2000)
        self.assertEqual(proportional_delta(3, 1.03), 0)
        self.assertGreater(proportional_delta(20, 1.03), 0)


class CaptureRetryTests(unittest.TestCase):
    def test_retries_black_capture_until_a_valid_frame_arrives(self):
        attempts = 0

        def grab():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise EmptyCaptureError("black")
            return "frame"

        with patch("yolo_rule_teacher.time.sleep"):
            self.assertEqual(grab_nonempty_frame(grab), "frame")
        self.assertEqual(attempts, 3)

    def test_reports_persistent_black_capture_after_bounded_retries(self):
        with patch("yolo_rule_teacher.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "after 2 fresh frames"):
                grab_nonempty_frame(
                    lambda: (_ for _ in ()).throw(EmptyCaptureError("black")),
                    attempts=2,
                )

    def test_does_not_swallow_unrelated_capture_errors(self):
        with self.assertRaisesRegex(ValueError, "capture failed"):
            grab_nonempty_frame(
                lambda: (_ for _ in ()).throw(ValueError("capture failed"))
            )


class ContinuousFireGateTests(unittest.TestCase):
    def test_fires_as_soon_as_target_is_visible(self):
        gate = ContinuousFireGate()
        self.assertEqual(gate.observe(True, 0), "fire")

    def test_retries_without_a_shot_limit_at_the_configured_interval(self):
        gate = ContinuousFireGate(retry_interval=.5)
        now = 0
        for expected_shots in range(1, 21):
            self.assertEqual(gate.observe(True, now), "fire")
            gate.register_fire(now)
            self.assertEqual(gate.shots_fired, expected_shots)
            now += .5

    def test_waits_for_retry_interval_while_any_target_is_visible(self):
        gate = ContinuousFireGate(retry_interval=.5)
        self.assertEqual(gate.observe(True, 0), "fire")
        gate.register_fire(0)
        self.assertEqual(gate.observe(True, .49), "cooldown")
        self.assertEqual(gate.observe(True, .5), "fire")

    def test_three_missing_frames_start_target_search(self):
        gate = ContinuousFireGate(missing_frames=3)
        self.assertEqual(gate.observe(False, .1), "aiming")
        self.assertEqual(gate.observe(False, .2), "aiming")
        self.assertEqual(gate.observe(False, .3), "target_not_detected")
        self.assertEqual(gate.target_loss_events, 1)
        self.assertEqual(gate.observe(False, .4), "searching")
        self.assertEqual(gate.observe(True, .5), "fire")


class SearchAndMovementTests(unittest.TestCase):
    def test_search_sweep_moves_right_then_left_and_exhausts(self):
        sweep = SearchSweep(step_counts=120, right_steps=2, left_steps=3)
        self.assertEqual([sweep.next_delta() for _ in range(5)], [120, 120, -120, -120, -120])
        self.assertIsNone(sweep.next_delta())

    def test_search_sweep_can_restart_after_target_is_lost(self):
        sweep = SearchSweep(step_counts=120, right_steps=1, left_steps=1)
        self.assertEqual(sweep.next_delta(), 120)
        sweep.reset()
        self.assertEqual(sweep.next_delta(), 120)

if __name__ == "__main__":
    unittest.main()
