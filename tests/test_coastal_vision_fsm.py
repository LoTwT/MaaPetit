from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maapetit.agent import coastal_vision as cv_mod
from maapetit.agent import fishing_vision as fv_mod


class CoastalAdaptiveTrackerEncapsulationTests(unittest.TestCase):
    def test_coupled_fields_are_read_only_and_transitions_enforce_bounds(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker(global_scale=0.1)
        self.assertEqual(tracker.global_scale, tracker.MIN_SCALE)
        self.assertIsNone(tracker.reticle_gain)
        self.assertEqual(tracker.verify_reject_streak, 0)
        self.assertEqual(tracker.last_ocean_mode, "init")

        for attr, value in (
            ("global_scale", 1.0),
            ("reticle_gain", (3.0, 3.0)),
            ("verify_reject_streak", 2),
            ("last_ocean_mode", "static"),
            ("ema_v", 50.0),
            ("fallback_streak", 1),
            ("hit_count", 1),
            ("false_positive_count", 1),
        ):
            with self.assertRaises(AttributeError):
                setattr(tracker, attr, value)

        with self.assertRaises(TypeError):
            tracker.branch_bias["primary"] = 9.0  # type: ignore[index]

        tracker.record_reticle_gain(0.05, 99.0)
        self.assertEqual(tracker.reticle_gain, (0.5, 40.0))

        tracker.observe_ai_ocean(has_ocean=True)
        self.assertEqual(tracker.last_ocean_mode, "ai_seg")
        tracker.observe_ai_ocean(has_ocean=False)
        self.assertEqual(tracker.last_ocean_mode, "ai_lost")

        cand = cv_mod.FishShadow(400.0, 300.0, 220, 45.0, (380, 285, 40, 30), 180.0, False, "day_neutral")
        self.assertIsNone(tracker.record_verify_result(verified=False, candidate=cand, now=1.0))
        self.assertEqual(tracker.verify_reject_streak, 1)
        self.assertIsNone(tracker.record_verify_result(verified=True, candidate=cand, now=2.0))
        self.assertEqual(tracker.verify_reject_streak, 0)


class RouteRecastTests(unittest.TestCase):
    def test_route_retry_uses_patrol_distance_and_tolerates_a_missed_frame(self) -> None:
        start = cv_mod.FishShadow(870, 182, 500, 40, (850, 167, 40, 30), 330)
        retry = cv_mod.RouteRecast(start, 10.0, 20.0)
        closer = replace(start, cx=840, cy=240, dist_to_player=275)
        self.assertIsNone(retry.observe([closer], 10.0))  # camera change before walking
        self.assertIsNone(retry.observe([], 10.3))
        self.assertIsNone(retry.observe([replace(start, dist_to_player=325)], 10.4))
        self.assertEqual(retry.observe([closer], 10.5), closer)
        self.assertFalse(retry.expired(10.5, 21.0))
        self.assertTrue(retry.expired(11.7, 21.7))
        self.assertTrue(retry.expired(10.0, 24.1))


class ReticleServoAndAimFsmTests(unittest.TestCase):
    def test_direct_approach_scales_and_splits_without_losing_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        ret = cv_mod.CastReticle("miss", 500, 500, 0.9, 0.4, 8, 50)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        self.assertEqual(servo.approach_move(ret, 900, 500, 400, direct=True), (998, 0))
        self.assertEqual(servo.approach_move(ret, 900, 500, 400), (320, 0))
        self.assertEqual(servo.approach_move(ret, 560, 500, 60, direct=True), servo.approach_move(ret, 560, 500, 60))
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.25)
        delta = servo.approach_move(ret, 200, 200, 424, direct=True)
        self.assertEqual(delta, (-1008, -806))
        chunks = cv_mod._split_reticle_move(*delta)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(all(abs(dy) <= 260 for _, dy in chunks))
        self.assertEqual((sum(x for x, _ in chunks), sum(y for _, y in chunks)), delta)
        self.assertEqual(servo.approach_move(ret, 1150, 500, 650, direct=True), (2184, 0))

    def test_coastal_direct_approach_only_on_first_live_move(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        initial = cv_mod.FishShadow(800, 340, 400, 82, (780, 325, 40, 30), 180, False, "ai_fish")
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        # Intermediate x positions from the camera before the final solid lock.
        for enabled, visible, positions, expected, waits_ms in (
            (True, True, [700, 700], [1344], [120, 30, 30]),  # Repeated capture: wait for fresh feedback.
            (True, True, [865], [1344], [120, 65]),  # A near miss turns solid without nudging.
            (True, True, [700, 840], [1344], [120, 30, 65]),  # Still moving, then locks.
            (True, True, [], [1344], [120]),  # Instant hit does not need an extra sample.
            (True, False, [700], [320, 320], [65, 65]),
            (False, True, [700], [320, 320], [65, 65]),
        ):
            with self.subTest(enabled=enabled, visible=visible, positions=positions):
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4, 4)
                rings = iter([
                    cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
                    *(cv_mod.CastReticle("miss", x, 340, 0.9, 0.4, 8, 50) for x in positions),
                    cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
                ])
                scans = iter([[fish] if visible else [], [fish]])
                waits: list[float] = []
                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=waits.append, log=lambda *a, **kw: None)
                with (
                    patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),  # type: ignore[arg-type]
                        SimpleNamespace(tool_tab_ready=False),  # type: ignore[arg-type]
                        mode="strict", ocean_side="right", initial_target=initial, tracker=tracker,
                        fish_detector=lambda _: next(scans, [fish]), direct_first_move=enabled,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual([c.args[1:] for c in move.call_args_list], [(chunk, 0) for dx in expected for chunk in ([448] * 3 if dx == 1344 else [dx])])
                self.assertEqual([round(sec * 1000) for sec in waits if 0.02 <= sec < 0.2], waits_ms)
                if len(expected) == 1:
                    expected_gain = 4.0 if positions else 3.872
                    self.assertEqual(tracker.reticle_gain, (expected_gain, 4.0))

    def test_flick_waits_for_stable_samples_and_recenters_before_probing(self) -> None:
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        for positions, stamps in (
            ([920, 920], [1, 2]),  # Overshoot inside the old probe radius.
            ([700, 700, 950, 950], [1, 1, 2, 3]),  # Same render returned twice.
            ([650, 750, 850, 970, 970], [1, 2, 3, 4, 5]),  # Still moving at sample three.
        ):
            with self.subTest(positions=positions):
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4, 4)
                samples = iter([(500, 0), *zip(positions, stamps), (900, 9)])
                moves: list[tuple[int, int, int]] = []
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)

                def detect(*_args, **_kwargs):
                    x, stamp = next(samples)
                    frame.fill(stamp)
                    return cv_mod.CastReticle("hit" if stamp == 9 else "miss", x, 340, 0.9, 0.4, 8, 50)

                def send(_ctrl, dx, dy, **_kwargs):
                    moves.append((int(frame[0, 0, 0]), dx, dy))
                    return True

                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=lambda _: None, log=lambda *a, **kw: None)
                with (
                    patch("maapetit.agent.navigation.controller.relative_camera", side_effect=send),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                        ocean_side="right", initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: [fish], direct_first_move=True,
                    )
                self.assertEqual(result.status, "hit_cast")
                corrections = [move for move in moves if move[0] != 0]
                self.assertEqual(len(corrections), 1)
                self.assertLess(corrections[0][1], 0)
                self.assertEqual(corrections[0][0], stamps[-1])

    def test_flick_waits_for_response_even_when_background_changes(self) -> None:
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        # Fresh frames and a little detector jitter are not evidence that either
        # the initial flick or subsequent correction has reached the game.
        positions = iter([500, 501, 500, 501, 800, 800, 801, 800, 900])
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        moves: list[tuple[int, int]] = []

        def detect(*_args, **_kwargs):
            x = next(positions)
            frame[0, 0, 0] += 1
            return cv_mod.CastReticle("hit" if x == 900 else "miss", x, 340, 0.9, 0.4, 8, 50)

        def send(_ctrl, dx, dy, **_kwargs):
            moves.append((int(frame[0, 0, 0]), dx))
            return True

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=lambda: frame, sleep=lambda _: None, log=lambda *a, **kw: None)
        with (
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=send),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                ocean_side="right", initial_target=fish, tracker=cv_mod.CoastalAdaptiveTracker(),
                fish_detector=lambda _: [fish], direct_first_move=True,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual({stamp for stamp, _ in moves}, {1, 6})
        self.assertEqual(len([dx for stamp, dx in moves if stamp == 6]), 1)

    def test_small_response_only_counts_for_close_corrections(self) -> None:
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        servo.send_split(None, start, 128, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(replace(start, cx=505)))
        self.assertFalse(servo.awaiting_response(replace(start, cx=505), near=True))
        self.assertTrue(servo.awaiting_response(replace(start, cy=365), near=True))
        self.assertTrue(servo.awaiting_response(replace(start, cx=501), near=True))

    def test_verified_center_nudge_waits_for_its_own_response(self) -> None:
        fish = cv_mod.FishShadow(680, 340, 400, 82, (660, 325, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = [0.0]
        logs: list[str] = []
        # Initial solid lock, verification, two delayed frames, then a new lock.
        samples = iter([("hit", 640)] * 2 + [("miss", 640)] * 2 + [("hit", 668)] * 2)

        def sleep(seconds):
            now[0] += seconds

        def detect(*_args, **_kwargs):
            state, x = next(samples)
            return cv_mod.CastReticle(state, x, 340, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=lambda: frame, sleep=sleep, log=lambda s, **kw: logs.append(s))
        with (
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(cv_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                reason="timeout", on_red=True, target=None,
            )) as cancel,
        ):
            result = cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                ocean_side="right", initial_target=fish, fish_detector=lambda _: [fish],
                direct_first_move=True, verify_fish_before_release=True,
            )
        self.assertEqual(result.status, "hit_cast")
        move.assert_called_once()
        cancel.assert_not_called()
        self.assertFalse(any("复测落点" in s for s in logs))

    def test_flick_rechecks_before_one_bounded_retry(self) -> None:
        fish = cv_mod.FishShadow(690, 340, 400, 82, (670, 325, 40, 30), 180, False, "ai_fish")
        for outcome, expected_moves in (
            ("late_hit", 1), ("retry_hit", 2), ("stuck", 2), ("frozen", 1), ("clamped_retry", 2),
        ):
            with self.subTest(outcome=outcome):
                moves: list[int] = []
                hints: list[object] = []
                logs: list[str] = []
                now = [0.0]
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                tracker = cv_mod.CoastalAdaptiveTracker()
                start_x = 640
                if outcome == "clamped_retry":
                    # Force a segmented approach with a retry still above the 90-count clamp threshold.
                    tracker.record_flick_result(overshot=True)
                    tracker.record_flick_result(overshot=True)
                    start_x = 590

                def sleep(seconds):
                    now[0] += seconds

                def detect(_coastal, _runtime, _img, *, hint_xy):
                    hints.append(hint_xy)
                    if outcome != "frozen":
                        frame[0, 0, 0] += 1
                    hit = (outcome == "late_hit" and any("复测落点" in s for s in logs)) or (
                        outcome == "retry_hit" and len(moves) == 2
                    )
                    return cv_mod.CastReticle("hit" if hit else "miss", 690 if hit else start_x, 340, 0.9, 0.4, 8, 50)

                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=sleep, log=lambda s, **kw: logs.append(s))
                with (
                    patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
                    patch("maapetit.agent.navigation.controller.relative_camera",
                          side_effect=lambda _c, dx, dy, **kw: moves.append(dx)),
                    patch.object(cv_mod, "detect_runtime_reticle", side_effect=detect),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                    patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                        reason="timeout", on_red=True, target=None,
                    )) as cancel,
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                        ocean_side="right", initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: [fish], direct_first_move=True,
                    )
                self.assertEqual(len(moves), expected_moves)
                self.assertTrue(any("复测落点" in s and "沿输入方向" in s for s in logs))
                self.assertGreaterEqual(hints.count(None), 2)
                if expected_moves == 2:
                    self.assertEqual(moves[1], round(moves[0] / 2))
                    self.assertIsNone(tracker.reticle_gain)
                if outcome.endswith("hit"):
                    self.assertEqual(result.status, "hit_cast")
                    cancel.assert_not_called()
                else:
                    cancel.assert_called_once()
                    reason = "out_of_range" if outcome == "clamped_retry" else "timeout"
                    self.assertEqual(cancel.call_args.args[0].reason, reason)

    def test_flick_rejects_delayed_motion_and_keeps_unobserved_axis_conservative(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        servo.send_split(None, start, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 750, 340, 0.9, 0.4, 8, 50))
        self.assertIsNone(tracker.reticle_gain)
        servo.send_split(None, start, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50))
        fresh = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        dx, _ = fresh.approach_move(start, 700, 340, 200, direct=True)
        _, dy = fresh.approach_move(start, 500, 540, 200, direct=True)
        self.assertLess(dy, dx)
        self.assertLess(dx, 640)

    def test_flick_learns_short_travel_only_after_independent_confirmation(self) -> None:
        for axis in (0, 1):
            with self.subTest(axis=axis):
                tracker = cv_mod.CoastalAdaptiveTracker()
                servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)

                def ring(pos):
                    x, y = (pos, 340) if axis == 0 else (640, pos)
                    return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

                # Actual gain 4.6 instead of 3.2: both motions fall outside the 25% gate.
                for start, sent, travel in [(100, 920, 200), (300, 230, 50)]:
                    move = (sent, 0) if axis == 0 else (0, sent)
                    servo.send_split(None, ring(start), *move, move_fn=lambda *a, **kw: True)
                    servo.calibrate(ring(start + travel), direct=start == 100)
                    if start == 100:
                        servo.calibrate(ring(start + travel))  # same command is not confirmation
                        self.assertIsNone(tracker.reticle_gain)
                fresh = cv_mod._ReticleServo(tracker, 1.0, flick=True)
                target = ring(400)
                delta = fresh.approach_move(ring(200), target.cx, target.cy, 200, direct=True)
                self.assertGreater(abs(delta[axis]) / 4.6, 150)
                self.assertLess(abs(delta[axis]) / 4.6, 200)

    def test_flick_does_not_learn_clipped_or_inconsistent_short_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for sent, travel in [(920, 200), (320, 0), (320, 70), (320, 50), (320, -50)]:
            servo.send_split(None, start, sent, 0, move_fn=lambda *a, **kw: True)
            servo.calibrate(cv_mod.CastReticle("miss", 500 + travel, 340, 0.9, 0.4, 8, 50), direct=sent == 920)
            self.assertIsNone(tracker.reticle_gain)

    def test_learned_vertical_flick_is_not_limited_to_four_inputs(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.2, 5.2)
        tracker.record_reticle_gain(5.2, 5.2)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 640, 480, 0.9, 0.4, 8, 50)
        dx, dy = servo.approach_move(start, 840, 80, 447, direct=True)
        self.assertAlmostEqual(dy / 5.2, -400, delta=1)
        self.assertAlmostEqual(dx / 5.2, 200, delta=1)
        events = []
        servo.send_split(None, start, dx, dy, move_fn=lambda _, x, y, **kw: events.append((x, y)),
                         between_chunks=lambda: events.append(None))
        self.assertEqual(events[1::2], [None] * 7)
        chunks = events[::2]
        self.assertTrue(all(abs(x) <= 460 and abs(y) <= 260 for x, y in chunks))
        self.assertEqual(tuple(map(sum, zip(*chunks))), (dx, dy))

    def test_late_response_and_reverse_correction_calibrate_fast_device(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)

        def ring(x, y=340):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        servo.send_split(None, ring(500), 998, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(ring(501, 360)))
        self.assertTrue(servo.awaiting_response(ring(490)))
        self.assertFalse(servo.awaiting_response(ring(999)))
        servo.calibrate(ring(999), direct=True)
        self.assertIsNone(tracker.reticle_gain)
        servo.send_split(None, ring(999), -200, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(ring(999)))
        self.assertFalse(servo.awaiting_response(ring(899)))
        servo.calibrate(ring(899))
        self.assertAlmostEqual(servo.gain_x, 2.06)

    def test_flick_learns_high_sensitivity_from_two_independent_corrections(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        start = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        for sign in (1, -1):
            servo = cv_mod._ReticleServo(tracker, 1.2, flick=True)
            servo.send_split(None, start, 120 * sign, 120 * sign, move_fn=lambda *a, **kw: True)
            end = replace(start, cx=start.cx + 100 * sign, cy=start.cy + 120 * sign)
            servo.calibrate(end)
            servo.calibrate(end)  # Re-reading one command must not count twice.
            if sign == 1:
                self.assertIsNone(tracker.reticle_gain)
        self.assertEqual(tracker.reticle_gain, (1.6, 1.6))  # 80% toward 1.2 on both axes.

    def test_flick_preserves_first_move_candidate_through_tiny_adjustment(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for sent, travel in [(400, 200), (-40, -20), (-160, -80)]:
            servo.send_split(None, start, sent, 0, move_fn=lambda *a, **kw: True)
            servo.calibrate(replace(start, cx=start.cx + travel), direct=sent == 400)
        self.assertAlmostEqual(servo.gain_x, 2.06)

    def test_flick_learns_from_coastal_corrections_despite_camera_shift(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()

        def ring(x, y):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        # Recorded first moves include a camera shift. Corrections are independent
        # observations on the locked camera, not confirmations of the first ratio.
        for start, move, settled, correction, after in (
            ((623, 248), (1042, 80), (741, 293), (320, 42), (795, 301)),
            ((624, 236), (577, -31), (691, 282), (260, -25), (730, 282)),
            ((624, 235), (326, 0), (666, 282), (246, -1), (704, 287)),
        ):
            servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
            servo.send_split(None, ring(*start), *move, move_fn=lambda *a, **kw: True)
            servo.calibrate(ring(*settled), direct=True)
            servo.send_split(None, ring(*settled), *correction, move_fn=lambda *a, **kw: True)
            servo.calibrate(ring(*after))

        fresh = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        self.assertGreater(fresh.gain_x, 5.0)
        self.assertLess(fresh.gain_x, 7.0)
        self.assertEqual(fresh.gain_y, 3.2)
        dx, dy = fresh.approach_move(ring(624, 235), 1024, 246, 400, direct=True)
        self.assertGreater(dx, 1900)
        self.assertLessEqual(dy, 36)

    def test_flick_does_not_promote_a_single_slow_correction(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        ret = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        servo.send_split(None, ret, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 554, 300, 0.9, 0.4, 8, 50))
        self.assertIsNone(tracker.reticle_gain)

    def test_flick_overrun_in_either_direction_falls_back_for_one_cast(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        fish = cv_mod.FishShadow(500, 340, 400, 82, (480, 325, 40, 30), 180, False, "ai_fish")
        target = cv_mod._TrackedFish.from_live(fish, 0.0)
        for x, y in ((800, 340), (500, 500)):
            self.assertTrue(tracker.allow_flick())
            start = cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)
            dx, dy = servo.approach_move(start, 500, 340, 300, direct=True)
            servo.send_split(None, start, dx, dy, move_fn=lambda *a, **kw: True)
            end = cv_mod.CastReticle("miss", 480 if dx else 500, 320 if dy else 340, 0.9, 0.4, 8, 50)
            self.assertTrue(servo.crossed_target(end, target))
            tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        self.assertTrue(tracker.allow_flick())

    def test_flick_distinguishes_frozen_capture_from_cast_radius_limit(self) -> None:
        for updated, reason in ((False, "timeout"), (True, "out_of_range")):
            with self.subTest(updated=updated):
                self._check_stalled_flick(updated, reason)

    def _check_stalled_flick(self, updated: bool, reason: str) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        def capture():
            if updated:
                frame[0, 0, 0] += 1  # Capture backend reuses the same buffer.
            return frame

        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        ring = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=capture, sleep=sleep, log=lambda *a, **kw: None)
        with (
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                reason="timeout", on_red=True, target=None,
            )) as cancel,
        ):
            cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: ring), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                ocean_side="right", initial_target=fish, fish_detector=lambda _: [fish], direct_first_move=True,
            )
        self.assertEqual(sum(call.args[1] for call in move.call_args_list), 998)
        cancel.assert_called_once()
        self.assertEqual(cancel.call_args.args[0].reason, reason)

    def test_partial_split_stops_and_discards_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        start = cv_mod.CastReticle("miss", 640, 540, 0.9, 0.4, 8, 50)
        end = cv_mod.CastReticle("miss", 640, 440, 0.9, 0.4, 8, 50)
        calls = []

        def send(_controller, dx, dy, **_kwargs):
            calls.append((dx, dy))
            return len(calls) != 2

        servo.send_split(object(), start, 0, -960, move_fn=send)
        self.assertEqual(calls, [(0, -240), (0, -240)])
        self.assertFalse(servo.has_motion_sample(end))
        self.assertIsNone(servo.predict_hint())
        servo.calibrate(end)
        self.assertEqual(tracker.reticle_gain, (4.0, 4.0))

    def test_direct_move_rejects_short_travel_but_learns_normal_gain(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        start = cv_mod.CastReticle("miss", 640, 540, 0.9, 0.4, 8, 50)
        for y in (440, 540, 120, 340):
            servo.send_split(object(), start, 0, -960, move_fn=lambda *a, **kw: True)
            end = cv_mod.CastReticle("miss", 640, y, 0.9, 0.4, 8, 50)
            servo.calibrate(end, direct=True)
            if y == 340:
                self.assertAlmostEqual(servo.gain_y, 4.36)
            else:
                self.assertEqual(tracker.reticle_gain, (4.0, 4.0))
            self.assertEqual(servo.is_clamped(end), y == 540)

    def test_reticle_servo_calibration_clamp_and_rollback(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        self.assertFalse(servo.calibrated)

        r0 = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        moves: list[tuple[int, int]] = []
        servo.send_single(object(), r0, 200, 0, move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)))
        r1 = cv_mod.CastReticle("miss", 600, 300, 0.9, 0.4, 8, 50)
        servo.calibrate(r1)
        self.assertTrue(servo.calibrated)
        self.assertIsNotNone(tracker.reticle_gain)
        assert tracker.reticle_gain is not None
        self.assertAlmostEqual(tracker.reticle_gain[0], 0.55 * 3.2 + 0.45 * 2.0, places=3)

        # Clamped when a large delta barely moves the reticle.
        servo.send_single(object(), r1, 150, 0, move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)))
        self.assertTrue(servo.is_clamped(cv_mod.CastReticle("miss", 602, 300, 0.9, 0.4, 8, 50)))
        self.assertFalse(servo.is_clamped(cv_mod.CastReticle("miss", 630, 300, 0.9, 0.4, 8, 50)))

        # Nudge slips off solid -> rolls back to original solid lock cleanly.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(controller=object(), sleep=lambda _s: None, capture=lambda: frame)
        seq = iter([
            cv_mod.CastReticle("miss", 620, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
        ])
        nudge_moves: list[tuple[int, int]] = []
        outcome = servo.try_nudge_with_rollback(
            rt,  # type: ignore[arg-type]
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
            40,
            -20,
            detect_reticle=lambda _f, _h: next(seq, None),
            move_fn=lambda _c, dx, dy, **_kw: nudge_moves.append((dx, dy)),
        )
        self.assertIsInstance(outcome, cv_mod._NudgeHit)
        assert isinstance(outcome, cv_mod._NudgeHit)
        self.assertTrue(outcome.rolled_back)
        self.assertEqual(nudge_moves, [(40, -20), (-40, 20)])

        # Nudge slips off both forward and rollback -> _NudgeSlipped.
        seq_fail = iter([
            cv_mod.CastReticle("miss", 620, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 600, 300, 0.9, 0.4, 8, 50),
        ])
        outcome_fail = servo.try_nudge_with_rollback(
            rt,  # type: ignore[arg-type]
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
            40,
            0,
            detect_reticle=lambda _f, _h: next(seq_fail, None),
            move_fn=lambda _c, dx, dy, **_kw: None,
        )
        self.assertIsInstance(outcome_fail, cv_mod._NudgeSlipped)
        self.assertFalse(servo.has_motion_sample(r1))

    def test_strict_mode_without_initial_target_cancels_cleanly_on_empty_scan(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = [0.0]

        def _sleep(sec: float) -> None:
            clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        rets = iter([
            cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("red", 900, 570, 0.2, 0.6, 0, 400),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None))

        with (
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                coastal,  # type: ignore[arg-type]
                fvision,  # type: ignore[arg-type]
                mode="strict",
                initial_target=None,
                ocean_side="left",
                fish_detector=lambda _f: [],
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "target_lost")

    def test_gold_only_first_frame_flicker_preserves_first_live_snap_for_camera_shift_reanchor(self) -> None:
        initial_gold = cv_mod.FishShadow(
            260.0, 220.0, 420, 80.0, (240, 200, 40, 40), 380.0, is_gold=True, source="ai_gold",
        )
        nearby_ordinary = cv_mod.FishShadow(
            290.0, 235.0, 320, 50.0, (270, 220, 40, 30), 360.0, is_gold=False, source="ai_fish",
        )
        shifted_gold = cv_mod.FishShadow(
            620.0, 260.0, 430, 82.0, (600, 240, 40, 40), 260.0, is_gold=True, source="ai_gold",
        )
        ret = cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50)
        logs: list[str] = []
        rt = SimpleNamespace(log=lambda msg, **_kw: logs.append(str(msg)))

        # Frame 1: gold fish flickers out while an ordinary fish sits within 75px of the pre-aim
        # coordinates. `preserve_metadata=True` must keep `first_live_snap=True` and
        # `first_snap_miss_streak=1` (while `live_synced` stays False).
        phase0 = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_initial(initial_gold, 0.0))
        phase1 = cv_mod._refresh_phase_from_scan(
            phase0,
            ret,
            [nearby_ordinary],
            0.12,
            track_coastal_target=True,
            quality_policy="gold_only",
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertIsInstance(phase1, cv_mod._ApproachTarget)
        assert isinstance(phase1, cv_mod._ApproachTarget)
        self.assertTrue(phase1.target.first_live_snap)
        self.assertEqual(phase1.target.first_snap_miss_streak, 1)
        self.assertFalse(phase1.target.live_synced)
        self.assertTrue(phase1.target.is_gold)

        # Frame 2: the real gold fish appears ~331px away (>210px snap radius, <=460px re-anchor
        # radius). Because `first_live_snap` and `first_snap_miss_streak=1` were preserved, frame 2
        # hits `next_miss >= 2` and re-anchors cleanly onto the shifted gold fish.
        phase2 = cv_mod._refresh_phase_from_scan(
            phase1,
            ret,
            [shifted_gold],
            0.24,
            track_coastal_target=True,
            quality_policy="gold_only",
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertIsInstance(phase2, cv_mod._ApproachTarget)
        assert isinstance(phase2, cv_mod._ApproachTarget)
        self.assertAlmostEqual(phase2.target.x, shifted_gold.cx)
        self.assertAlmostEqual(phase2.target.y, shifted_gold.cy)
        self.assertFalse(phase2.target.first_live_snap)
        self.assertEqual(phase2.target.first_snap_miss_streak, 0)
        self.assertTrue(phase2.target.live_synced)
        self.assertTrue(any("已重锚" in m for m in logs))

    def test_verified_center_nudge_splits_large_vertical_delta_and_ignores_failed_send(self) -> None:
        fish = cv_mod.FishShadow(640, 380, 400, 82, (620, 365, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(20.0, 20.0)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        moves: list[tuple[int, int]] = []

        def send(_ctrl, dx, dy, **_kw):
            self.assertLessEqual(abs(dy), 300)
            moves.append((dx, dy))
            return True

        ret = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.96, 0, 190)
        sleeps: list[float] = []
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda s: sleeps.append(s),
            log=lambda *a, **kw: None,
        )
        res = cv_mod._confirm_verified_hit(
            ret=ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(fish, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=0,
            quality_policy="all",
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame),
            detect_reticle=lambda _f, _h: ret,
            scan_fish=lambda _f, _ex, _snap: [fish],
            abort_check=None,
            move_fn=send,
            monotonic_fn=lambda: 0.0,
        )
        self.assertIsInstance(res, cv_mod._RecheckContinue)
        self.assertGreaterEqual(len(moves), 2)
        self.assertEqual(sum(dy for _, dy in moves), 560)
        self.assertEqual(sleeps, [cv_mod._CAST_CHUNK_GAP_S] * (len(moves) - 1))

        # Failed send_single must not record stale motion into servo history.
        servo.send_single(object(), ret, 0, 500, move_fn=lambda *_a, **_kw: False)
        self.assertFalse(servo.has_motion_sample(ret))

    def test_legacy_servo_clamp_uses_expected_travel_for_high_gain(self) -> None:
        high_tracker = cv_mod.CoastalAdaptiveTracker()
        high_tracker.record_reticle_gain(20.0, 20.0)
        high_servo = cv_mod._ReticleServo(high_tracker, 1.0, flick=True)
        before = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        high_servo.send_single(object(), before, 100, 0, move_fn=lambda *_a, **_kw: True)
        # 100 counts / 20 gain = 5px expected; moving 5px is normal fine tracking, not clamped.
        self.assertFalse(high_servo.is_clamped(cv_mod.CastReticle("miss", 505, 340, 0.9, 0.4, 8, 50)))
        # Larger 440-count step (22px expected) moving only 1px is genuinely clamped.
        high_servo.send_single(object(), before, 440, 0, move_fn=lambda *_a, **_kw: True)
        self.assertTrue(high_servo.is_clamped(cv_mod.CastReticle("miss", 501, 340, 0.9, 0.4, 8, 50)))

    def test_high_dpi_calibrated_servo_scales_step_and_direct_budget(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(25.0, 25.0)
        tracker.record_reticle_gain(25.0, 25.0)
        self.assertEqual(tracker.reticle_gain, (25.0, 25.0))
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        ret = cv_mod.CastReticle("miss", 500, 500, 0.9, 0.4, 8, 50)
        # Non-direct fine approach at 60px should scale with gain (~825 counts) instead of stalling at 160 counts.
        dx, dy = servo.approach_move(ret, 560, 500, 60.0)
        self.assertEqual(dx, 825)
        self.assertEqual(dy, 0)
        # Direct vertical flick at 240px (6000 counts) should reach near-full distance instead of clipping at 2600.
        _, d_dy = servo.approach_move(ret, 500, 260, 240.0, direct=True)
        self.assertLessEqual(d_dy, -5800)
        # Uncalibrated servo keeps conservative count caps.
        uncal_servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        u_dx, _ = uncal_servo.approach_move(ret, 800, 500, 300.0)
        self.assertLessEqual(abs(u_dx), 360)

    def test_detect_cast_reticle_red_fast_paths_skip_full_frame_bobber_scan(self) -> None:
        frame = np.full((720, 1280, 3), (60, 120, 60), dtype=np.uint8)
        # Draw a crisp hollow red ellipse + center mark matching the invalid-cast ring geometry.
        cv_mod.cv2.ellipse(frame, (640, 420), (34, 24), 0, 0, 360, (15, 15, 245), 2)
        cv_mod.cv2.circle(frame, (640, 420), 4, (15, 15, 245), -1)

        vision = cv_mod.CoastalVision()
        with (
            patch.object(cv_mod, "get_reticle_classifier", return_value=None),
            patch.object(vision, "_match_bobber_in_crop", wraps=vision._match_bobber_in_crop) as bobber_match,
        ):
            # 1. With hint_xy near the red reticle: only local crop bobber check runs, never full-frame.
            ret_hint = vision.detect_cast_reticle(frame, hint_xy=(650, 425))
            self.assertIsNotNone(ret_hint)
            assert ret_hint is not None
            self.assertEqual(ret_hint.state, "red")
            self.assertAlmostEqual(ret_hint.cx, 640, delta=6)
            self.assertAlmostEqual(ret_hint.cy, 420, delta=6)
            self.assertLessEqual(bobber_match.call_count, 1)

            # 2. With prefer_red=True (cancel-pull path): zero bobber template scans at all.
            bobber_match.reset_mock()
            ret_pref = vision.detect_cast_reticle(frame, prefer_red=True)
            self.assertIsNotNone(ret_pref)
            assert ret_pref is not None
            self.assertEqual(ret_pref.state, "red")
            self.assertAlmostEqual(ret_pref.cx, 640, delta=6)
            self.assertAlmostEqual(ret_pref.cy, 420, delta=6)
            bobber_match.assert_not_called()

        # 3. Odd crop origin must enter local crop fast path and round identically to full-frame scan.
        ai_coords: list[tuple[int, int]] = []
        cc_shapes: list[tuple[int, int]] = []
        orig_cc = cv_mod.cv2.connectedComponentsWithStats

        def _spy_cc(mask, *args, **kwargs):
            cc_shapes.append((int(mask.shape[0]), int(mask.shape[1])))
            return orig_cc(mask, *args, **kwargs)

        class _RecordingAI:
            def classify(self, _bgr: np.ndarray, cx: int, cy: int, **_kw: object) -> object:
                ai_coords.append((cx, cy))
                return SimpleNamespace(label="red", confidence=0.95)

        odd_frame = np.full((720, 1280, 3), (60, 120, 60), dtype=np.uint8)
        cv_mod.cv2.ellipse(odd_frame, (641, 421), (34, 24), 0, 0, 360, (15, 15, 245), 2)
        cv_mod.cv2.circle(odd_frame, (641, 421), 4, (15, 15, 245), -1)
        with (
            patch.object(cv_mod, "get_reticle_classifier", return_value=_RecordingAI()),
            patch.object(cv_mod.cv2, "connectedComponentsWithStats", side_effect=_spy_cc),
        ):
            ret_full = vision.detect_cast_reticle(odd_frame, prefer_red=True)
            ret_odd_crop = vision.detect_cast_reticle(odd_frame, hint_xy=(641, 421))
        self.assertIsNotNone(ret_full)
        self.assertIsNotNone(ret_odd_crop)
        assert ret_full is not None and ret_odd_crop is not None
        self.assertEqual((ret_odd_crop.cx, ret_odd_crop.cy), (ret_full.cx, ret_full.cy))
        self.assertEqual(ai_coords, [(ret_full.cx, ret_full.cy), (ret_full.cx, ret_full.cy)])
        self.assertEqual(cc_shapes, [(720, 1280), (280, 360)])

    def test_awaiting_target_steering_step_cancels_when_target_is_lost(self) -> None:
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), vertical_scale=1.0)
        ret = cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50)
        evidence = cv_mod._AimEvidence(last_frame=np.zeros((720, 1280, 3), dtype=np.uint8))
        rt = SimpleNamespace(log=lambda *_a, **_kw: None)

        strict_res = cv_mod._compute_steering_step(
            cv_mod._AwaitingTarget(),
            ret,
            servo,
            predictive_lead=False,
            evidence=evidence,
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertEqual(
            strict_res,
            cv_mod._ExitNeedCancelPull(reason="target_lost", abort_triggered=False, target=None),
        )

    def test_flick_y_axis_learns_large_vertical_undershoot_and_ignores_tiny_y_pan(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(3.4, 2.94)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)

        # Tiny direct Y input (|dy| < 200) dominated by LMB camera pan must not drag gain_y down,
        # nor plant an anomaly candidate that gets promoted by a follow-up correction.
        r0 = cv_mod.CastReticle("miss", 370, 485, 0.9, 0.4, 8, 50)
        servo.send_split(object(), r0, 300, -140, move_fn=lambda *_a, **_kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 460, 440, 0.9, 0.4, 8, 50), direct=True)
        self.assertAlmostEqual(servo.gain_y, 2.94, places=2)

        r0b = cv_mod.CastReticle("miss", 370, 485, 0.9, 0.4, 8, 50)
        servo.send_split(object(), r0b, 0, -150, move_fn=lambda *_a, **_kw: True)
        r0c = cv_mod.CastReticle("miss", 370, 465, 0.9, 0.4, 8, 50)  # observed 7.5x, must NOT be seeded as candidate!
        servo.calibrate(r0c, direct=True)
        servo.send_split(object(), r0c, 0, -210, move_fn=lambda *_a, **_kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 370, 435, 0.9, 0.4, 8, 50))
        self.assertAlmostEqual(servo.gain_y, 2.94, places=2)

        # Large vertical undershoot (observed 6.67 vs 2.94 = 2.27x) followed by consistent correction (7.0)
        # must break the Catch-22 deadlock and promote gain_y immediately.
        r1 = cv_mod.CastReticle("miss", 365, 487, 0.9, 0.4, 8, 50)
        servo.send_split(object(), r1, 0, -894, move_fn=lambda *_a, **_kw: True)
        r2 = cv_mod.CastReticle("miss", 365, 353, 0.9, 0.4, 8, 50)
        servo.calibrate(r2, direct=True)
        servo.send_split(object(), r2, 0, -210, move_fn=lambda *_a, **_kw: True)
        r3 = cv_mod.CastReticle("miss", 365, 323, 0.9, 0.4, 8, 50)
        servo.calibrate(r3)
        self.assertGreater(servo.gain_y, 5.5)

    def test_flick_settle_exits_after_second_sample_when_far_and_nearly_stopped(self) -> None:
        frame1 = np.full((720, 1280, 3), 20, dtype=np.uint8)
        frame2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
        frame3 = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frames = iter([frame1, frame1, frame2, frame3, frame3])
        initial = cv_mod.FishShadow(640, 180, 400, 82, (620, 165, 40, 30), 280, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(3.5, 3.5)
        rings = iter([
            cv_mod.CastReticle("miss", 640, 480, 0.9, 0.4, 8, 50),  # start
            cv_mod.CastReticle("miss", 640, 360, 0.9, 0.4, 8, 50),  # settle #1
            cv_mod.CastReticle("miss", 640, 348, 0.9, 0.4, 8, 50),  # settle #2 -> fast exit + move
            cv_mod.CastReticle("hit", 640, 180, 0.95, 0.97, 0, 195),  # hit after 1st correction
        ])
        moves: list[tuple[int, int]] = []
        sleeps: list[float] = []
        logs: list[str] = []
        rt = SimpleNamespace(
            controller=object(),
            stopped=False,
            capture_vertical_scale=1.0,
            capture=lambda: next(frames, frame3),
            sleep=lambda s: sleeps.append(s),
            log=lambda msg, **_kw: logs.append(msg),
            find_text=lambda *_a, **_kw: None,
        )
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        cv_stub = SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None))
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, cv_stub, fv_stub,  # type: ignore[arg-type]
                mode="strict",
                initial_target=initial,
                ocean_side="left",
                fish_detector=lambda _f: [initial],
                tracker=tracker,
                verify_fish_before_release=False,
                predictive_lead=False,
                direct_first_move=True,
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertAlmostEqual(sleeps[0], 0.20, places=3)
        settle_logs = [m for m in logs if m.startswith("首段复测：")]
        self.assertEqual(len(settle_logs), 2)
        self.assertTrue(settle_logs[1].endswith("结束观察。"))

    def test_fast_cancel_pull_short_circuits_on_red_and_scales_down_and_ocean_side_pulls(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(6.0, 7.2)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        sleeps: list[float] = []
        rt = SimpleNamespace(
            controller=object(),
            stopped=False,
            capture=lambda: frame,
            sleep=lambda s: sleeps.append(s),
            log=lambda *_a, **_kw: None,
        )

        # 1. Already on red -> fast_red_release returns immediately without dragging.
        moves: list[tuple[int, int]] = []
        ev_red = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("red", 640, 300, 0.9, 0.8, 0, 100))
        plan_fast = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_red,
            detect_reticle=lambda *_a: None,
            move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)),
            ocean_side="left",
            cancel_direction="down",
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=True,
        )
        self.assertEqual(plan_fast, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertEqual(moves, [])

        # 2. cancel_direction="down" with scaled_cancel_pull=True scales down pull by gain_y (130 * 7.2 = 936),
        #    pulls near bank on attempt 4, and crosses past the initial X to explore the opposite bank on attempt 5
        #    (both when reticle is visible and when blind).
        down_moves: list[tuple[int, int]] = []
        down_attempts = [0]

        def _detect_on_5th(_f, _h):
            down_attempts[0] += 1
            if down_attempts[0] == 4:
                return cv_mod.CastReticle("miss", 380, 480, 0.9, 0.4, 8, 50)
            if down_attempts[0] >= 5:
                return cv_mod.CastReticle("red", 660, 560, 0.9, 0.8, 0, 100)
            return cv_mod.CastReticle("miss", 520, 420, 0.9, 0.4, 8, 50)

        ev_down = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 520, 260, 0.9, 0.4, 8, 50))
        plan_down = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_down,
            detect_reticle=_detect_on_5th,
            move_fn=lambda _c, dx, dy, **_kw: down_moves.append((dx, dy)),
            ocean_side=None,
            cancel_direction="down",
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_down, cv_mod._ReleaseCancelled(reason="timeout", on_red=True, target=None))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in down_moves))
        # Attempt 4 sent -840 (520 -> 380); attempt 5 must send +1680 (380 -> 660) so net dx > +700 past start X!
        self.assertGreater(sum(dx for dx, _ in down_moves), 700)
        self.assertEqual(sum(dy for _, dy in down_moves), 936 * 5)

        # Blind down-cancel (detect_reticle returns None until attempt 5): attempt 5 still crosses past start X!
        blind_down_moves: list[tuple[int, int]] = []
        blind_down_attempts = [0]

        def _detect_blind_5th(_f, _h):
            blind_down_attempts[0] += 1
            if blind_down_attempts[0] >= 5:
                return cv_mod.CastReticle("red", 660, 560, 0.9, 0.8, 0, 100)
            return None

        ev_down_blind = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 520, 260, 0.9, 0.4, 8, 50))
        plan_down_blind = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="no_reticle", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_down_blind,
            detect_reticle=_detect_blind_5th,
            move_fn=lambda _c, dx, dy, **_kw: blind_down_moves.append((dx, dy)),
            ocean_side=None,
            cancel_direction="down",
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_down_blind, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in blind_down_moves))
        self.assertGreater(sum(dx for dx, _ in blind_down_moves), 700)

        # Partial chunk send failure on attempt 4: blind attempt 5 compensates ONLY the succeeded chunks.
        part_moves: list[tuple[int, int, bool]] = []
        part_attempts = [0]
        neg_chunks_seen = [0]

        def _part_move(_c, dx: int, dy: int, **_kw) -> bool:
            if dx < 0:
                neg_chunks_seen[0] += 1
                ok = neg_chunks_seen[0] <= 2  # only first 2 of 4 chunks (-420 total) succeed!
                part_moves.append((dx, dy, ok))
                return ok
            part_moves.append((dx, dy, True))
            return True

        def _detect_part_5th(_f, _h):
            part_attempts[0] += 1
            if part_attempts[0] >= 5:
                return cv_mod.CastReticle("red", 660, 560, 0.9, 0.8, 0, 100)
            return None

        ev_part = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 520, 260, 0.9, 0.4, 8, 50))
        plan_part = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="no_reticle", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_part,
            detect_reticle=_detect_part_5th,
            move_fn=_part_move,
            ocean_side=None,
            cancel_direction="down",
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_part, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        # Attempt 4 succeeded with -420 counts (2 of 4 chunks of -210); attempt 5 sends +420 + 840 = +1260 (net +840).
        succeeded_dx = sum(dx for dx, _dy, ok in part_moves if ok)
        self.assertEqual(succeeded_dx, 840)

        # 3. ocean_side="left" with scaled_cancel_pull=True scales drag_dx/drag_dy beyond 480/260
        #    and splits into bounded chunks; blind (r_hint=None) also scales with gain.
        side_moves: list[tuple[int, int]] = []
        ev_side = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 420, 260, 0.9, 0.4, 8, 50))
        plan_side = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_side,
            detect_reticle=lambda *_a: cv_mod.CastReticle("red", 960, 560, 0.9, 0.8, 0, 100),
            move_fn=lambda _c, dx, dy, **_kw: side_moves.append((dx, dy)),
            ocean_side="left",
            cancel_direction=None,
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_side, cv_mod._ReleaseCancelled(reason="timeout", on_red=True, target=None))
        self.assertEqual(sum(dx for dx, _ in side_moves), 1560)
        self.assertEqual(sum(dy for _, dy in side_moves), 1080)
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in side_moves))

        blind_moves: list[tuple[int, int]] = []
        ev_blind = cv_mod._AimEvidence(last_frame=frame, last_ret=None)
        plan_blind = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="no_reticle", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_blind,
            detect_reticle=lambda *_a: cv_mod.CastReticle("red", 960, 560, 0.9, 0.8, 0, 100),
            move_fn=lambda _c, dx, dy, **_kw: blind_moves.append((dx, dy)),
            ocean_side="left",
            cancel_direction=None,
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_blind, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertEqual(sum(dx for dx, _ in blind_moves), 720)
        self.assertEqual(sum(dy for _, dy in blind_moves), 648)
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in blind_moves))

        # 4. Multi-pond ocean_side fallback: when far bank (980, 570) stays wet on attempts 0–1,
        #    attempt 2 pulls back toward player's near walkway (750, 500) instead of repeating 980x570!
        pond_moves_by_attempt: list[list[tuple[int, int]]] = []
        pond_cur: list[tuple[int, int]] = []
        pond_attempt = [0]

        def _pond_detect(_f, _h):
            pond_moves_by_attempt.append(list(pond_cur))
            pond_cur.clear()
            pond_attempt[0] += 1
            if pond_attempt[0] <= 2:
                return cv_mod.CastReticle("miss", 960, 560, 0.9, 0.4, 8, 50)  # wet adjacent pond!
            return cv_mod.CastReticle("red", 750, 500, 0.9, 0.8, 0, 100)  # hit player walkway!

        ev_pond = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 420, 260, 0.9, 0.4, 8, 50))
        plan_pond = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_pond,
            detect_reticle=_pond_detect,
            move_fn=lambda _c, dx, dy, **_kw: pond_cur.append((dx, dy)),
            ocean_side="left",
            cancel_direction=None,
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_pond, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertEqual(len(pond_moves_by_attempt), 3)
        # Attempt 2 moved from (960, 560) back left & up toward (750, 500): negative dx and negative dy!
        self.assertLess(sum(dx for dx, _ in pond_moves_by_attempt[2]), -1000)
        self.assertLess(sum(dy for _, dy in pond_moves_by_attempt[2]), -300)

        # 5. Blind ocean_side fallback varies direction: +dx (0..2), straight down (3..4), -dx (5..6).
        blind_multi_by_attempt: list[list[tuple[int, int]]] = []
        blind_cur: list[tuple[int, int]] = []
        blind_count = [0]

        def _blind_detect_6th(_f, _h):
            blind_multi_by_attempt.append(list(blind_cur))
            blind_cur.clear()
            blind_count[0] += 1
            if blind_count[0] >= 6:
                return cv_mod.CastReticle("red", 640, 520, 0.9, 0.8, 0, 100)
            return None

        ev_blind2 = cv_mod._AimEvidence(last_frame=frame, last_ret=None)
        plan_blind2 = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="no_reticle", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=ev_blind2,
            detect_reticle=_blind_detect_6th,
            move_fn=lambda _c, dx, dy, **_kw: blind_cur.append((dx, dy)),
            ocean_side="left",
            cancel_direction=None,
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
            fast_red_release=False,
            scaled_cancel_pull=True,
        )
        self.assertEqual(plan_blind2, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertGreater(sum(dx for dx, _ in blind_multi_by_attempt[0]), 0)
        self.assertEqual(sum(dx for dx, _ in blind_multi_by_attempt[3]), 0)
        self.assertLess(sum(dx for dx, _ in blind_multi_by_attempt[5]), 0)

    def test_confirm_verified_hit_unseen_hit_casts_immediately_and_reuses_fresh_post_nudge_frame(self) -> None:
        frame0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        target = cv_mod.FishShadow(640, 340, 400, 82, (620, 325, 40, 30), 180, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        hit_ret = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195)

        # 1. Unseen fish + stable solid lock casts immediately with zero extra sleep and logs cov/tr.
        sleeps1: list[float] = []
        logs1: list[str] = []
        rt1 = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame0,
            sleep=lambda s: sleeps1.append(s), log=lambda m, **_kw: logs1.append(m),
        )
        res_unseen = cv_mod._confirm_verified_hit(
            ret=hit_ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=0,
            quality_policy="all",
            runtime=rt1,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame0),
            detect_reticle=lambda _f, _h: hit_ret,
            scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None,
            move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.0,
        )
        self.assertIsInstance(res_unseen, cv_mod._ExitHitLocked)
        self.assertEqual(sleeps1, [])
        self.assertTrue(any("cov=0.97, tr=0" in m for m in logs1))

        # 2. reuse_frame skips duplicate capture/detect_reticle while still running abort_check and scan_fish.
        cap_calls = [0]
        det_calls = [0]
        scan_calls = [0]
        abort_calls = [0]
        rt2 = SimpleNamespace(
            stopped=False, controller=object(),
            capture=lambda: (cap_calls.__setitem__(0, cap_calls[0] + 1), frame1)[1],
            sleep=lambda _s: None, log=lambda *_a, **_kw: None,
        )
        res_reuse = cv_mod._confirm_verified_hit(
            ret=hit_ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=1,
            quality_policy="all",
            runtime=rt2,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame0),
            detect_reticle=lambda _f, _h: (det_calls.__setitem__(0, det_calls[0] + 1), hit_ret)[1],
            scan_fish=lambda _f, _ex, _snap: (scan_calls.__setitem__(0, scan_calls[0] + 1), [target])[1],
            abort_check=lambda _f, _r: (abort_calls.__setitem__(0, abort_calls[0] + 1), None)[1],
            move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.0,
            reuse_frame=frame1,
            reuse_anchor_xy=(615, 340),
        )
        self.assertIsInstance(res_reuse, cv_mod._ExitHitLocked)
        self.assertEqual(cap_calls[0], 0)
        self.assertEqual(det_calls[0], 0)
        self.assertEqual(scan_calls[0], 1)
        self.assertEqual(abort_calls[0], 1)

        # 2b. R2: Reuse frame with unseen fish MUST check drift against pre-nudge anchor:
        #     - 170px jump (610 -> 780) on gold target with no detected fish -> REJECTS cast!
        #     - 25px normal nudge (610 -> 635) with no detected fish -> STILL casts in 0 captures!
        #     - Missing reuse_anchor_xy with no detected fish -> REJECTS cast!
        gold_target = cv_mod.FishShadow(650, 340, 400, 82, (630, 325, 40, 30), 160, True, "ai_gold")
        jumped_ret = cv_mod.CastReticle("hit", 780, 340, 0.95, 0.97, 0, 195)
        res_jump = cv_mod._confirm_verified_hit(
            ret=jumped_ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(gold_target, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=1,
            quality_policy="gold_only",
            runtime=rt2,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame0),
            detect_reticle=lambda _f, _h: jumped_ret,
            scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None,
            move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.0,
            reuse_frame=frame1,
            reuse_anchor_xy=(610, 340),
        )
        self.assertIsInstance(res_jump, cv_mod._RecheckContinue)

        small_nudge_ret = cv_mod.CastReticle("hit", 635, 340, 0.95, 0.97, 0, 195)
        res_small = cv_mod._confirm_verified_hit(
            ret=small_nudge_ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(gold_target, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=1,
            quality_policy="gold_only",
            runtime=rt2,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame0),
            detect_reticle=lambda _f, _h: small_nudge_ret,
            scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None,
            move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.0,
            reuse_frame=frame1,
            reuse_anchor_xy=(610, 340),
        )
        self.assertIsInstance(res_small, cv_mod._ExitHitLocked)

        res_no_anchor = cv_mod._confirm_verified_hit(
            ret=small_nudge_ret,
            phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(gold_target, 0.0)),
            now_t=0.0,
            aim_deadline=4.5,
            center_nudges_done=1,
            quality_policy="all",
            runtime=rt2,  # type: ignore[arg-type]
            servo=servo,
            evidence=cv_mod._AimEvidence(last_frame=frame0),
            detect_reticle=lambda _f, _h: small_nudge_ret,
            scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None,
            move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.0,
            reuse_frame=frame1,
        )
        self.assertIsInstance(res_no_anchor, cv_mod._RecheckContinue)

        # 3. End-to-end flick aim: fresh post-nudge frame reuses capture (3 total captures, not 4);
        #    duplicate post-nudge frame does NOT reuse and captures a fresh 4th frame.
        off_target = cv_mod.FishShadow(650, 340, 400, 82, (630, 325, 40, 30), 160, False, "ai_fish")
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # (a) Fresh post-nudge frame (frame1 != frame0): 4 captures total (1 init + 2 before nudge + 1 reused after nudge).
        tr_fresh = cv_mod.CoastalAdaptiveTracker()
        tr_fresh.record_reticle_gain(5.0, 5.0)
        tr_fresh.record_reticle_gain(5.0, 5.0)
        fresh_caps = iter([frame0, frame0, frame0, frame1])
        fresh_cap_count = [0]
        fresh_rings = iter([
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # 40px >= 38px
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # recheck #1 -> nudges
            cv_mod.CastReticle("hit", 635, 340, 0.95, 0.97, 0, 195),  # fresh post-nudge frame -> reused!
        ])
        rt_fresh = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: (fresh_cap_count.__setitem__(0, fresh_cap_count[0] + 1), next(fresh_caps, frame1))[1],
            sleep=lambda _s: None, log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            res_a = cv_mod.aim_and_cast_reticle(
                rt_fresh, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(fresh_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=off_target, ocean_side="right",
                fish_detector=lambda _f: [off_target], tracker=tr_fresh,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res_a.status, "hit_cast")
        self.assertEqual(fresh_cap_count[0], 4)

        # (b) Duplicate post-nudge frame (frame0 == frame0): must NOT reuse; captures 5th frame!
        tr_dup = cv_mod.CoastalAdaptiveTracker()
        tr_dup.record_reticle_gain(5.0, 5.0)
        tr_dup.record_reticle_gain(5.0, 5.0)
        dup_caps = iter([frame0, frame0, frame0, frame0, frame1])
        dup_cap_count = [0]
        dup_rings = iter([
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # initial hit
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # recheck #1 -> nudges
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # duplicate frame -> ret_fresh=False
            cv_mod.CastReticle("hit", 635, 340, 0.95, 0.97, 0, 195),  # fresh recheck #2 -> casts!
        ])
        rt_dup = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: (dup_cap_count.__setitem__(0, dup_cap_count[0] + 1), next(dup_caps, frame1))[1],
            sleep=lambda _s: None, log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            res_b = cv_mod.aim_and_cast_reticle(
                rt_dup, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(dup_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=off_target, ocean_side="right",
                fish_detector=lambda _f: [off_target], tracker=tr_dup,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res_b.status, "hit_cast")
        self.assertEqual(dup_cap_count[0], 5)

        # (c) 37px offset (< 38.0px flick threshold) skips center nudge and casts directly.
        tr_37 = cv_mod.CoastalAdaptiveTracker()
        tr_37.record_reticle_gain(5.0, 5.0)
        tr_37.record_reticle_gain(5.0, 5.0)
        moves_37: list[tuple[int, int]] = []
        rings_37 = iter([
            cv_mod.CastReticle("hit", 613, 340, 0.95, 0.97, 0, 195),  # 37px < 38px
            cv_mod.CastReticle("hit", 613, 340, 0.95, 0.97, 0, 195),
        ])
        rt_37 = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: frame0, sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves_37.append((dx, dy)) or True),
        ):
            res_c = cv_mod.aim_and_cast_reticle(
                rt_37, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings_37, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=off_target, ocean_side="right",
                fish_detector=lambda _f: [off_target], tracker=tr_37,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res_c.status, "hit_cast")
        self.assertEqual(moves_37, [])

    def test_flick_post_miss_half_pullback_recovers_and_small_offset_skips_center_nudge(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        initial = cv_mod.FishShadow(780, 325, 400, 82, (760, 310, 40, 30), 160, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(3.3, 3.3)
        near_fish = cv_mod.FishShadow(780, 325, 400, 82, (760, 310, 40, 30), 160, False, "ai_fish")
        rings = iter([
            cv_mod.CastReticle("miss", 500, 325, 0.9, 0.4, 8, 50),  # start
            None,  # missing #1
            None,  # missing #2 -> pullback!
            cv_mod.CastReticle("hit", 750, 325, 0.95, 0.97, 0, 195),  # recovered hit (30px < 32px offset)
            cv_mod.CastReticle("hit", 750, 325, 0.95, 0.97, 0, 195),  # verify recheck -> casts directly!
        ])
        moves: list[tuple[int, int]] = []
        logs: list[str] = []
        rt = SimpleNamespace(
            controller=object(),
            stopped=False,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda msg, **_kw: logs.append(msg),
            find_text=lambda *_a, **_kw: None,
        )
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        cv_stub = SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None))
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, cv_stub, fv_stub,  # type: ignore[arg-type]
                mode="strict",
                initial_target=initial,
                ocean_side="right",
                fish_detector=lambda _f: [near_fish],
                tracker=tracker,
                verify_fish_before_release=True,
                predictive_lead=False,
                direct_first_move=True,
                unhide_upward_on_miss=True,
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertTrue(any("限幅回拉" in m for m in logs))
        self.assertFalse(any("抛竿前收心" in m for m in logs))
        self.assertTrue(any(dx < 0 and dy == 0 for dx, dy in moves))

    def test_fast_settle_exit_preserves_overshoot_flag_and_stale_red_disables_fast_release(self) -> None:
        # 1. Far overshoot with 12px drift on sample 2 exits fast AND preserves flick_overran=True.
        f1 = np.full((720, 1280, 3), 10, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 30, dtype=np.uint8)
        f3 = np.full((720, 1280, 3), 50, dtype=np.uint8)
        frames = iter([f1, f1, f2, f3, f3])
        target = cv_mod.FishShadow(640, 340, 400, 82, (620, 325, 40, 30), 160, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(3.5, 3.5)
        rings = iter([
            cv_mod.CastReticle("miss", 400, 340, 0.9, 0.4, 8, 50),  # start
            cv_mod.CastReticle("miss", 700, 340, 0.9, 0.4, 8, 50),  # settle #1 (crossed 640)
            cv_mod.CastReticle("miss", 712, 340, 0.9, 0.4, 8, 50),  # settle #2 (gap=72>50, drift=12<=18)
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),  # hit
        ])
        rt = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: next(frames, f3), sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        cv_stub = SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None))
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, cv_stub, fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker,
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertTrue(tracker.flick_overran)

        # 2. Timeout right after moving off red:
        #    (a) Duplicate pre-move frame must NOT re-enable fast_red_release!
        #    (b) Fresh changed frame showing `miss` updates last_ret to water (no fast red release).
        #    (c) Fresh changed frame confirming still `red` safely enables fast_red_release.
        clock = [0.0]

        def _sleep_expire(s: float) -> None:
            clock[0] += s + 10.0

        f2 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        cap_seq = iter([f1, f1])
        rt_timeout = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: next(cap_seq, f1), sleep=_sleep_expire,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        cancel_kwargs: list[dict[str, object]] = []
        cancel_last_states: list[str | None] = []

        def _fake_cancel(*_a, **kw):
            cancel_kwargs.append(dict(kw))
            ev = kw.get("evidence")
            last_r = getattr(ev, "last_ret", None)
            cancel_last_states.append(None if last_r is None else str(last_r.state))
            return cv_mod._ReleaseCancelled(reason="timeout", on_red=False, target=None)

        # (a) Duplicate pre-move frame (f1 unchanged): fast_red_release MUST stay False!
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(cv_mod, "_execute_cancel_pull", side_effect=_fake_cancel),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f1, cancel_reason="timeout")),
        ):
            cv_mod.aim_and_cast_reticle(
                rt_timeout, ad,
                SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100)),
                fv_stub,  # type: ignore[arg-type]
                mode="strict", timeout_s=4.5, initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=cv_mod.CoastalAdaptiveTracker(),
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(len(cancel_kwargs), 1)
        self.assertFalse(cancel_kwargs[0]["fast_red_release"])
        self.assertTrue(cancel_kwargs[0]["scaled_cancel_pull"])

        # (b) Fresh changed frame (f2 != f1) shows `miss`: last_ret updated to water!
        clock[0] = 0.0
        cancel_kwargs.clear()
        cancel_last_states.clear()
        cap_seq = iter([f1, f1, f2])
        moved_off_rings = iter([
            cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("miss", 620, 340, 0.9, 0.4, 8, 50),  # fresh post-move frame is water!
        ])
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(cv_mod, "_execute_cancel_pull", side_effect=_fake_cancel),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f2, cancel_reason="timeout")),
        ):
            cv_mod.aim_and_cast_reticle(
                rt_timeout, ad,
                SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(moved_off_rings, None)),
                fv_stub,  # type: ignore[arg-type]
                mode="strict", timeout_s=4.5, initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=cv_mod.CoastalAdaptiveTracker(),
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(len(cancel_kwargs), 1)
        self.assertEqual(cancel_last_states[0], "miss")
        self.assertTrue(cancel_kwargs[0]["scaled_cancel_pull"])

        # (c) Fresh changed frame (f2 != f1) confirms reticle is still `red`: fast_red_release enabled safely!
        clock[0] = 0.0
        cancel_kwargs.clear()
        cancel_last_states.clear()
        cap_seq = iter([f1, f1, f2])
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(cv_mod, "_execute_cancel_pull", side_effect=_fake_cancel),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f2, cancel_reason="timeout")),
        ):
            cv_mod.aim_and_cast_reticle(
                rt_timeout, ad,
                SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100)),
                fv_stub,  # type: ignore[arg-type]
                mode="strict", timeout_s=4.5, initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=cv_mod.CoastalAdaptiveTracker(),
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(len(cancel_kwargs), 1)
        self.assertEqual(cancel_last_states[0], "red")
        self.assertTrue(cancel_kwargs[0]["fast_red_release"])
        self.assertTrue(cancel_kwargs[0]["scaled_cancel_pull"])

        # (d) R1 main-loop path: after moving off red, re-entering the main loop with repeated
        #     duplicate pre-move frames until response timeout must keep fast_red_release=False!
        clock[0] = 0.0
        cancel_kwargs.clear()
        cancel_last_states.clear()
        loop_caps = [0]

        def _cap_dup() -> np.ndarray:
            loop_caps[0] += 1
            return f1

        def _sleep_step(s: float) -> None:
            clock[0] += s

        rt_loop_dup = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=_cap_dup, sleep=_sleep_step,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
            patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(cv_mod, "_execute_cancel_pull", side_effect=_fake_cancel),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f1, cancel_reason="timeout")),
        ):
            cv_mod.aim_and_cast_reticle(
                rt_loop_dup, ad,
                SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100)),
                fv_stub,  # type: ignore[arg-type]
                mode="strict", timeout_s=4.5, initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=cv_mod.CoastalAdaptiveTracker(),
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertGreaterEqual(loop_caps[0], 3)  # entered main loop multiple times on duplicate frames
        self.assertEqual(len(cancel_kwargs), 1)
        self.assertFalse(cancel_kwargs[0]["fast_red_release"])
        self.assertTrue(cancel_kwargs[0]["scaled_cancel_pull"])

        # (e) Timed-stop abort on flick (`abort_triggered=True`, `fast_red_release=False`, `scaled_cancel_pull=True`)
        #     with stale red must NOT short-circuit `on_red=True`; non-flick (`scaled_cancel_pull=False`) keeps old behavior.
        ev_abort = cv_mod._AimEvidence(last_frame=f1, last_ret=cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100))
        servo_abort = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        abort_moves: list[tuple[int, int]] = []
        rt_abort = SimpleNamespace(
            controller=object(), stopped=False, capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None,
        )
        plan_flick = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="duration_reached", abort_triggered=True, target=None),
            runtime=rt_abort, servo=servo_abort, evidence=ev_abort,  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: cv_mod.CastReticle("miss", 620, 340, 0.9, 0.4, 8, 50),
            move_fn=lambda _c, dx, dy, **_kw: abort_moves.append((dx, dy)) or True,
            ocean_side="right", cancel_direction=None, verify_fish_before_release=False,
            quality_policy="all", track_coastal_target=True,
            fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertIsInstance(plan_flick, cv_mod._ReleaseCancelled)
        assert isinstance(plan_flick, cv_mod._ReleaseCancelled)
        self.assertFalse(plan_flick.on_red)
        self.assertGreater(len(abort_moves), 0)

        ev_non_flick = cv_mod._AimEvidence(last_frame=f1, last_ret=cv_mod.CastReticle("red", 500, 340, 0.9, 0.8, 0, 100))
        plan_non_flick = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="duration_reached", abort_triggered=True, target=None),
            runtime=rt_abort, servo=servo_abort, evidence=ev_non_flick,  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: cv_mod.CastReticle("miss", 620, 340, 0.9, 0.4, 8, 50),
            move_fn=lambda *_a, **_kw: True,
            ocean_side="right", cancel_direction=None, verify_fish_before_release=False,
            quality_policy="all", track_coastal_target=True,
            fast_red_release=False, scaled_cancel_pull=False,
        )
        self.assertIsInstance(plan_non_flick, cv_mod._ReleaseCancelled)
        assert isinstance(plan_non_flick, cv_mod._ReleaseCancelled)
        self.assertTrue(plan_non_flick.on_red)

    def test_persistent_red_stuck_counts_five_stalled_moves_and_resets_on_progress_or_missing(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 260, False, "ai_fish")
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        def _run(seq: list[cv_mod.CastReticle | None]) -> tuple[cv_mod.AimResult, list[str]]:
            rings = iter(seq)
            logs: list[str] = []
            idx = [0]

            def _cap() -> np.ndarray:
                idx[0] += 1
                return np.full((720, 1280, 3), idx[0] % 200, dtype=np.uint8)

            rt = SimpleNamespace(
                controller=object(), stopped=False, capture_vertical_scale=1.0,
                capture=_cap, sleep=lambda _s: None,
                log=lambda m, **_kw: logs.append(m), find_text=lambda *_a, **_kw: None,
            )
            tracker = cv_mod.CoastalAdaptiveTracker()
            tracker.record_reticle_gain(3.5, 3.5)
            with (
                patch("maapetit.agent.fishing_vision.set_left_hold"),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
                patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None)),
                patch.object(cv_mod, "_settle_cancelled_release", side_effect=lambda plan, **_kw: cv_mod.AimResult("cancelled", frame, cancel_reason=plan.reason)),
            ):
                res = cv_mod.aim_and_cast_reticle(
                    rt, ad,
                    SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None)),
                    fv_stub,  # type: ignore[arg-type]
                    mode="strict", initial_target=target, ocean_side="right",
                    fish_detector=lambda _f: [target], tracker=tracker,
                    verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
                )
            return res, logs

        # 1. Baseline red + 5 stalled closed-loop red observations -> early out_of_range.
        stalled_seq: list[cv_mod.CastReticle | None] = [
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 630, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 640, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 650, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 660, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 670, 340, 0.9, 0.8, 0, 100),
        ]
        res1, logs1 = _run(stalled_seq)
        self.assertEqual(res1.status, "cancelled")
        self.assertEqual(res1.cancel_reason, "out_of_range")
        self.assertTrue(any("不可抛红区" in m for m in logs1))

        # 2. Missing frame resets counter.
        reset_seq: list[cv_mod.CastReticle | None] = [
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 630, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 640, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 650, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 660, 340, 0.9, 0.8, 0, 100),
            None,
            cv_mod.CastReticle("red", 670, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
        ]
        res2, logs2 = _run(reset_seq)
        self.assertEqual(res2.status, "hit_cast")
        self.assertFalse(any("不可抛红区" in m for m in logs2))

        # 3. Normal progress (>=18px) resets counter.
        progress_seq: list[cv_mod.CastReticle | None] = [
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 620, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 630, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 640, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 650, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 660, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 690, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("red", 700, 340, 0.9, 0.8, 0, 100),
            cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
        ]
        res3, logs3 = _run(progress_seq)
        self.assertEqual(res3.status, "hit_cast")
        self.assertFalse(any("不可抛红区" in m for m in logs3))

    def test_flick_high_gain_lost_reticle_scales_and_splits_up_to_two_pullbacks(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(860, 200, 400, 82, (840, 185, 40, 30), 260, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(6.5, 7.5)
        tracker.record_reticle_gain(6.5, 7.5)
        rings = iter([
            cv_mod.CastReticle("miss", 500, 420, 0.9, 0.4, 8, 50),  # start -> large flick (+2340, -1650)
            None,  # missing #1
            None,  # missing #2 -> pullback #1 (scaled & split!)
            None,  # missing #3
            None,  # missing #4 -> pullback #2 (scaled & split!)
            cv_mod.CastReticle("hit", 855, 205, 0.95, 0.97, 0, 195),  # recovered hit!
            cv_mod.CastReticle("hit", 855, 205, 0.95, 0.97, 0, 195),  # verify recheck
        ])
        moves: list[tuple[int, int]] = []
        logs: list[str] = []
        rt = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: frame, sleep=lambda _s: None,
            log=lambda msg, **_kw: logs.append(msg), find_text=lambda *_a, **_kw: None,
        )
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        cv_stub = SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None))
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, cv_stub, fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res.status, "hit_cast")
        # Both pullback #1 and #2 must fire, exceed old +-460/+-260 cap in total, and stay split per chunk.
        self.assertTrue(any("第 1 次自适应限幅回拉" in m for m in logs))
        self.assertTrue(any("第 2 次自适应限幅回拉" in m for m in logs))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in moves))
        neg_x_sum = sum(dx for dx, _dy in moves if dx < 0)
        pos_y_sum = sum(dy for _dx, dy in moves if dy > 0)
        self.assertLess(neg_x_sum, -1200)
        self.assertGreater(pos_y_sum, 900)

    def test_awaiting_response_forward_diagonal_travel_and_retry_near_threshold(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(6.0, 6.0)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 350, 0.9, 0.4, 8, 50)
        servo.send_single(object(), start, 600, 0, move_fn=lambda *_a, **_kw: True)  # expected (+100, 0)

        # Diagonal boundary slide: actual=9.43px, progress=5.0px (>= max(3.5, 3.3)) -> accepted.
        diag_forward = cv_mod.CastReticle("miss", 505, 358, 0.9, 0.4, 8, 50)
        self.assertFalse(servo.awaiting_response(diag_forward, near=False))

        # Nearly-perpendicular jitter (dx=2, dy=8), perpendicular, or backward MUST be rejected!
        jitter = cv_mod.CastReticle("miss", 502, 358, 0.9, 0.4, 8, 50)  # progress=2.0 < 3.5
        perp = cv_mod.CastReticle("miss", 501, 362, 0.9, 0.4, 8, 50)  # progress=1.0
        backward = cv_mod.CastReticle("miss", 488, 350, 0.9, 0.4, 8, 50)  # progress=-12.0
        still = cv_mod.CastReticle("miss", 503, 352, 0.9, 0.4, 8, 50)  # actual=3.6 < 8.0
        self.assertTrue(servo.awaiting_response(jitter, near=False))
        self.assertTrue(servo.awaiting_response(perp, near=False))
        self.assertTrue(servo.awaiting_response(backward, near=False))
        self.assertTrue(servo.awaiting_response(still, near=False))

        # Near mode accepts actual>=6.0 with progress>=max(2.5, 0.35*actual).
        near_diag = cv_mod.CastReticle("miss", 503, 356, 0.9, 0.4, 8, 50)  # actual=6.71, progress=3.0 >= 2.5
        self.assertFalse(servo.awaiting_response(near_diag, near=True))

    def test_cancel_pull_final_attempt_stays_on_player_bank_instead_of_far_land(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(6.0, 7.5)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        # ocean_side="left": far_land_tx=980 (adjacent pond on right!), final player bank=(640, 650).
        # Start near player bank (660, 520) across attempts 0..5, then verify attempt 6 pulls
        # toward (640, 650) (dx < 0, dy > 0) instead of jumping back out to far_land_tx=980 (dx > 0)!
        ev = cv_mod._AimEvidence(last_frame=frame, last_ret=cv_mod.CastReticle("miss", 520, 420, 0.9, 0.4, 8, 50))
        pulls = iter([
            cv_mod.CastReticle("miss", 900, 550, 0.9, 0.4, 8, 50),  # after attempt 0
            cv_mod.CastReticle("miss", 940, 560, 0.9, 0.4, 8, 50),  # after attempt 1
            cv_mod.CastReticle("miss", 760, 505, 0.9, 0.4, 8, 50),  # after attempt 2
            cv_mod.CastReticle("miss", 720, 505, 0.9, 0.4, 8, 50),  # after attempt 3
            cv_mod.CastReticle("miss", 660, 515, 0.9, 0.4, 8, 50),  # after attempt 4
            cv_mod.CastReticle("miss", 660, 520, 0.9, 0.4, 8, 50),  # after attempt 5 -> attempt 6 targets (640, 650)
            cv_mod.CastReticle("red", 640, 650, 0.9, 0.8, 0, 100),  # after attempt 6 -> RED on lower center bank!
        ])
        attempt_sums: list[tuple[int, int]] = []
        cur_sum = [0, 0]

        def _move(_c, dx: int, dy: int, **_kw) -> bool:
            cur_sum[0] += dx
            cur_sum[1] += dy
            return True

        def _cap() -> np.ndarray:
            attempt_sums.append((cur_sum[0], cur_sum[1]))
            cur_sum[0] = 0
            cur_sum[1] = 0
            return frame

        logs: list[str] = []
        rt = SimpleNamespace(controller=object(), stopped=False, capture=_cap, sleep=lambda _s: None, log=lambda m, **_kw: logs.append(m))
        plan = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=None),
            runtime=rt, servo=servo, evidence=ev,  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: next(pulls, None),
            move_fn=_move, ocean_side="left", cancel_direction=None,
            verify_fish_before_release=True, quality_policy="all", track_coastal_target=True,
            fast_red_release=True, scaled_cancel_pull=True,
        )
        self.assertIsInstance(plan, cv_mod._ReleaseCancelled)
        assert isinstance(plan, cv_mod._ReleaseCancelled)
        self.assertTrue(plan.on_red)
        # Attempt 0 pulls toward far_land_tx=980 (dx > 0); attempt 6 stays on lower center bank (640, 650): dx < 0, dy > 0!
        self.assertGreater(attempt_sums[0][0], 0)
        self.assertLess(attempt_sums[6][0], 0)
        self.assertGreater(attempt_sums[6][1], 0)
        self.assertTrue(any("取消回拉命中红区" in m and "dir=left" in m and "alt=" not in m for m in logs))

        # F2: When reticle is lost (r_hint is None), final attempt 6 pulls straight down (dx == 0),
        #     avoiding a large blind sideways fling right before release.
        blind_sums: list[tuple[int, int]] = []
        b_sum = [0, 0]

        def _b_move(_c, dx: int, dy: int, **_kw) -> bool:
            b_sum[0] += dx
            b_sum[1] += dy
            return True

        def _b_cap() -> np.ndarray:
            blind_sums.append((b_sum[0], b_sum[1]))
            b_sum[0] = 0
            b_sum[1] = 0
            return frame

        ev_blind = cv_mod._AimEvidence(last_frame=frame, last_ret=None)
        rt_b = SimpleNamespace(controller=object(), stopped=False, capture=_b_cap, sleep=lambda _s: None, log=lambda *_a, **_kw: None)
        plan_b = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="no_reticle", abort_triggered=False, target=None),
            runtime=rt_b, servo=servo, evidence=ev_blind,  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: None,
            move_fn=_b_move, ocean_side="left", cancel_direction=None,
            verify_fish_before_release=True, quality_policy="all", track_coastal_target=True,
            fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertIsInstance(plan_b, cv_mod._ReleaseCancelled)
        self.assertEqual(len(blind_sums), 7)
        self.assertEqual(blind_sums[6][0], 0)
        self.assertGreater(blind_sums[6][1], 0)

    def test_flick_calibration_dual_governance_cold_start_and_overshoot_protection(self) -> None:
        from maapetit.agent.flick_calibration import GainHistory

        # 1. Cold-start GainHistory escapes early low poison (3.32) in <= 4 confirmed-large casts.
        cold = GainHistory((None, None))
        g = cold.accept(1, 3.3204, 3.2, confirmed_large=False)
        self.assertAlmostEqual(g, 3.3204, places=4)
        g = cold.accept(1, 6.2, g, confirmed_large=True)
        self.assertAlmostEqual(g, round(3.3204 * 1.35, 4), places=4)
        g = cold.accept(1, 7.2, g, confirmed_large=True)
        self.assertGreater(g, 6.0)
        g = cold.accept(1, 7.5, g, confirmed_large=False)
        self.assertGreater(g, 6.4)

        # 2. Disk-seeded steady-state GainHistory ignores a single near-shore outlier,
        #    and only widens step after two consecutive same-direction confirmed large shifts.
        seeded = GainHistory((6.0, 7.5))
        for _ in range(3):
            seeded.accept(1, 7.5, 7.5, confirmed_large=False)
        after_one = seeded.accept(1, 4.5, 7.5, confirmed_large=True)
        self.assertAlmostEqual(after_one, 7.5, places=4)
        after_two = seeded.accept(1, 4.5, 7.5, confirmed_large=True)
        self.assertLess(after_two, 6.9)  # widened to -20% cap after 2 consecutive casts

        # 3. Without overshoot, a regular closed-loop correction updates X at 0.45 weight
        #    (so gain_x is not pinned low after a soft first move), whereas X overshoot still
        #    blocks upward closed-loop X push and preserves Y candidates across allow_flick().
        rt = SimpleNamespace(
            stopped=False, frame_viewport=None,
            log=lambda *_a, **_kw: None,
        )
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 3.5)
        tracker.record_reticle_gain(4.0, 3.5)
        tracker.begin_flick(rt, "pond")  # type: ignore[arg-type]
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        # First move on X observes 3.8 (within tolerance); closed-loop step then observes 4.8 -> updates at 0.45 weight!
        r0 = cv_mod.CastReticle("miss", 500, 400, 0.9, 0.4, 8, 50)
        servo.send_single(object(), r0, 380, 0, move_fn=lambda *_a, **_kw: True)
        r1 = cv_mod.CastReticle("miss", 600, 400, 0.9, 0.4, 8, 50)  # observed=3.8 -> 0.8*4.0 + 0.2*3.8 = 3.96
        servo.calibrate(r1, direct=True)
        assert tracker._flick_trial is not None
        direct_val_x = tracker._flick_trial.values[0]
        self.assertIsNotNone(direct_val_x)
        assert direct_val_x is not None
        self.assertAlmostEqual(direct_val_x, 3.96, places=4)
        servo.send_single(object(), r1, 144, 0, move_fn=lambda *_a, **_kw: True)
        r2 = cv_mod.CastReticle("miss", 630, 400, 0.9, 0.4, 8, 50)  # observed=4.8 -> 0.55*3.96 + 0.45*4.8 = 4.338
        servo.calibrate(r2, direct=False)
        self.assertAlmostEqual(tracker._flick_trial.values[0] or 0.0, 4.338, places=4)

        # When X overshot on first move (without direct learn), closed-loop cannot push X UP.
        tracker_os = cv_mod.CoastalAdaptiveTracker()
        tracker_os.record_reticle_gain(6.0, 3.5)
        tracker_os.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tracker_os._flick_trial is not None
        tracker_os._flick_trial.overshot_axes[0] = True
        servo_os = cv_mod._ReticleServo(tracker_os, 1.0, flick=True)
        servo_os.send_single(object(), r0, 210, 0, move_fn=lambda *_a, **_kw: True)
        servo_os.calibrate(cv_mod.CastReticle("miss", 530, 400, 0.9, 0.4, 8, 50), direct=False)  # obs=7.0 > 6.0
        self.assertIsNone(tracker_os._flick_trial.values[0])

        # 4. Partial commit on 多次纠偏 (<=6 corrections): commits confirmed_large Y axis only!
        #    Also tests closed-loop undershoot lowered threshold (sent=105, delta=15 -> obs=7.0).
        tracker2 = cv_mod.CoastalAdaptiveTracker()
        tracker2.record_reticle_gain(4.0, 3.3)
        tracker2.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tracker2._flick_trial is not None
        servo2 = cv_mod._ReticleServo(tracker2, 1.0, flick=True)
        # Two undershoot closed-loop Y steps (sent=105, delta=15 -> observed=7.0) + 4 corrections total.
        for step_i in range(4):
            tracker2._flick_trial.motion(direct=False, probing=False, retry=False)
            if step_i < 2:
                p0 = cv_mod.CastReticle("miss", 500, 400, 0.9, 0.4, 8, 50)
                servo2.send_single(object(), p0, 0, 105, move_fn=lambda *_a, **_kw: True)
                p1 = cv_mod.CastReticle("miss", 500, 415, 0.9, 0.4, 8, 50)
                servo2.calibrate(p1, direct=False)
        self.assertEqual(tracker2._flick_trial.rejected, "多次纠偏")
        self.assertTrue(tracker2._flick_trial.confirmed_large[1])
        self.assertFalse(tracker2._flick_trial.confirmed_large[0])
        tracker2.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        self.assertIsNotNone(tracker2.reticle_gain)
        assert tracker2.reticle_gain is not None
        self.assertGreater(tracker2.reticle_gain[1], 3.3 * 1.2)
        self.assertAlmostEqual(tracker2.reticle_gain[0], 4.0, places=4)

        # 5. X-only consecutive overshoots must NOT clear Y cross-cast _correction_gain candidates.
        tracker3 = cv_mod.CoastalAdaptiveTracker()
        tracker3.confirm_correction_gain(1, 7.4)
        tracker3.record_flick_result(overshot=True, axes=(True, False))
        tracker3.record_flick_result(overshot=True, axes=(True, False))
        self.assertFalse(tracker3.allow_flick())
        self.assertEqual(tracker3._correction_gain.get(1), [7.4])

    def test_center_nudge_does_not_calibrate_or_count_as_trial_correction(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(650, 340, 400, 82, (630, 325, 40, 30), 160, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 5.0)
        tracker.record_reticle_gain(5.0, 5.0)
        rt = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            capture=lambda: frame, sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        tracker.begin_flick(rt, "pond")  # type: ignore[arg-type]
        # Reticle starts at hit off-center by 40px (>36px) -> center_nudge moves by ~140 counts,
        # but solid-ring magnet only moves reticle 15px (would falsely look like gain=9.3!).
        rings = iter([
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # initial hit
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),  # recheck #1 -> triggers center_nudge
            cv_mod.CastReticle("hit", 625, 340, 0.95, 0.97, 0, 195),  # post-nudge (only 15px moved!)
            cv_mod.CastReticle("hit", 625, 340, 0.95, 0.97, 0, 195),  # recheck #2 -> casts!
        ])
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        cv_stub = SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings, None))
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, cv_stub, fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res.status, "hit_cast")
        assert tracker._flick_trial is not None
        self.assertEqual(tracker._flick_trial.corrections, 0)
        self.assertIsNone(tracker._flick_trial.values[0])

    def test_confirmed_large_snapshot_not_overwritten_by_regular_closed_loop_and_partial_send_pullback(self) -> None:
        # 1. R3: Confirmed-large snapshot (6.0) must NOT be overwritten by a later regular closed-loop step (3.8).
        rt = SimpleNamespace(stopped=False, frame_viewport=None, log=lambda *_a, **_kw: None)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(rt, "pond")  # type: ignore[arg-type]
        tracker.record_reticle_gain(4.0, 3.3, observed=(True, True))
        tracker.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        tracker.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tracker._flick_trial is not None
        tracker.record_reticle_gain(4.0, 6.0, observed=(False, True), confirmed_large=(False, True))
        tracker.record_reticle_gain(4.0, 3.8, observed=(False, True), confirmed_large=(False, False))
        self.assertEqual(tracker._flick_trial.values[1], 6.0)
        self.assertEqual(tracker._flick_trial.confirmed_large_values[1], 6.0)
        for _ in range(4):
            tracker._flick_trial.motion(direct=False, probing=False, retry=False)
        tracker.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        assert tracker.reticle_gain is not None
        self.assertAlmostEqual(tracker.reticle_gain[1], round(3.3 * 1.35, 4), places=4)

        # 2. R6: Partial first-move send failure must scale pullback ONLY by actually sent chunks
        #    (and skip pullback completely when the very first chunk fails).
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(860, 340, 400, 82, (840, 325, 40, 30), 260, False, "ai_fish")
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # (a) First chunk fails -> actual_delta=(0,0) -> NO pullback at all!
        tracker_a = cv_mod.CoastalAdaptiveTracker()
        tracker_a.record_reticle_gain(6.0, 6.0)
        tracker_a.record_reticle_gain(6.0, 6.0)
        rings_a = iter([
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            None, None, None, None, None, None,
        ])
        logs_a: list[str] = []
        rt_a = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: frame, sleep=lambda _s: None,
            log=lambda m, **_kw: logs_a.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=False),
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled("no_reticle", False, None)),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", frame, cancel_reason="no_reticle")),
        ):
            cv_mod.aim_and_cast_reticle(
                rt_a, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings_a, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker_a,
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertFalse(any("限幅回拉" in m for m in logs_a))

        # (b) Mid-split failure (1st chunk +460 succeeds, 2nd fails) -> pullback scales to 460, NOT 2160!
        tracker_b = cv_mod.CoastalAdaptiveTracker()
        tracker_b.record_reticle_gain(6.0, 6.0)
        tracker_b.record_reticle_gain(6.0, 6.0)
        rings_b = iter([
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            None, None, None, None,
            cv_mod.CastReticle("hit", 855, 340, 0.95, 0.97, 0, 195),
        ])
        calls_b = [0]
        moves_b: list[tuple[int, int]] = []

        def _move_b(_c, dx: int, dy: int, **_kw) -> bool:
            calls_b[0] += 1
            if calls_b[0] == 2:
                return False  # fail 2nd chunk of first flick!
            moves_b.append((dx, dy))
            return True

        rt_b = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: frame, sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_move_b),
        ):
            res_b = cv_mod.aim_and_cast_reticle(
                rt_b, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings_b, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker_b,
                verify_fish_before_release=False, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res_b.status, "hit_cast")
        pullback_dx = sum(dx for dx, _dy in moves_b if dx < 0)
        # Actual sent was ~460 (50% + 35% <= 391), must never overshoot past -460!
        self.assertGreaterEqual(pullback_dx, -460)
        self.assertLess(pullback_dx, 0)

    def test_stalled_red_exits_immediately_and_slipped_nudge_does_not_reuse_later_hit_frame(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 20, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
        f3 = np.full((720, 1280, 3), 60, dtype=np.uint8)
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # 1. F1: Stalled red reticle with small expected travel (~15.5px -> awaiting_response=True,
        #    is_clamped=False) MUST still exit immediately with reason="timeout" (no bounded retry)
        #    and fast-release on fresh red without extra cancel pull moves.
        target = cv_mod.FishShadow(708, 340, 400, 82, (688, 325, 40, 30), 160, False, "ai_fish")
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        tracker.record_reticle_gain(4.0, 4.0)
        t_val = [0.0]

        def _mono() -> float:
            return t_val[0]

        def _sleep(s: float) -> None:
            t_val[0] += max(0.05, s)

        # Initial miss -> direct flick -> settle on red (680, 340) 28px from target (708, 340)
        # -> closed-loop sends ~62 counts (expected=15.5px in [10,20) => awaiting_response=True, is_clamped=False!)
        # -> stays stuck until awaiting_response deadline -> immediate timeout exit + fast_red_release!
        frame_idx = [0]

        def _fresh_frame() -> np.ndarray:
            frame_idx[0] += 1
            return np.full((720, 1280, 3), min(250, frame_idx[0] * 5), dtype=np.uint8)

        ring_idx = [0]

        def _stalled_red(*_a, **_kw) -> cv_mod.CastReticle:
            ring_idx[0] += 1
            if ring_idx[0] == 1:
                return cv_mod.CastReticle("miss", 520, 340, 0.9, 0.4, 8, 50)
            return cv_mod.CastReticle("red", 680, 340, 0.9, 0.8, 0, 100)

        logs: list[str] = []
        rt = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=_fresh_frame, sleep=_sleep,
            log=lambda m, **_kw: logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.task_control.task_time") as tt,
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            tt.monotonic.side_effect = _mono
            res = cv_mod.aim_and_cast_reticle(
                rt, ad, SimpleNamespace(detect_cast_reticle=_stalled_red), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tracker,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "timeout")
        self.assertTrue(any("落点未响应移动，取消本次瞄准（timeout）" in m for m in logs))
        self.assertFalse(any("纠偏响应不足" in m for m in logs))
        self.assertTrue(any("落点已在不可抛红区，直接松手取消" in m for m in logs))

        # 2. If post-nudge frame slips to "miss", just_center_nudged is cleared so a subsequent
        #    closed-loop "hit" still performs a fresh capture inside _confirm_verified_hit.
        off_target = cv_mod.FishShadow(650, 340, 400, 82, (630, 325, 40, 30), 160, False, "ai_fish")
        tracker2 = cv_mod.CoastalAdaptiveTracker()
        tracker2.record_reticle_gain(5.0, 5.0)
        tracker2.record_reticle_gain(5.0, 5.0)
        cap_count = [0]
        frames2 = iter([f0, f0, f0, f1, f2, f3])
        rings2 = iter([
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),   # cap #2: hit (40px off)
            cv_mod.CastReticle("hit", 610, 340, 0.95, 0.97, 0, 195),   # cap #3: recheck -> nudges
            cv_mod.CastReticle("miss", 625, 340, 0.90, 0.40, 8, 50),   # cap #4: slipped to miss -> clears flag & steers
            cv_mod.CastReticle("hit", 648, 340, 0.95, 0.97, 0, 195),   # cap #5: new hit -> MUST NOT reuse!
            cv_mod.CastReticle("hit", 648, 340, 0.95, 0.97, 0, 195),   # cap #6: fresh recheck -> casts!
        ])
        rt2 = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: (cap_count.__setitem__(0, cap_count[0] + 1), next(frames2, f3))[1],
            sleep=lambda _s: None, log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
        ):
            res2 = cv_mod.aim_and_cast_reticle(
                rt2, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(rings2, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=off_target, ocean_side="right",
                fish_detector=lambda _f: [off_target], tracker=tracker2,
                verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
            )
        self.assertEqual(res2.status, "hit_cast")
        self.assertEqual(cap_count[0], 6)

    def test_r7_scaled_unhide_mid_aim_pullback_chained_unseen_confirm_and_cancel_bank_waypoints(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # 1. Opening no_reticle at gain_y=7.5 ramps unhide progressively: -240 -> -375 -> -562 (all chunks <=260).
        target = cv_mod.FishShadow(640, 340, 400, 82, (620, 325, 40, 30), 160, False, "ai_fish")
        tr_unhide = cv_mod.CoastalAdaptiveTracker()
        tr_unhide.record_reticle_gain(4.7, 7.5)
        tr_unhide.record_reticle_gain(4.7, 7.5)
        # (a) Shallow lip recovers on step 1 with gentle -240 only.
        shallow_moves: list[tuple[int, int]] = []
        shallow_logs: list[str] = []
        shallow_rings = iter([
            None,  # streak 1
            None,  # streak 2 -> gentle dy=-240
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
        ])
        rt_shallow = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: f0, sleep=lambda _s: None,
            log=lambda m, **_kw: shallow_logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: shallow_moves.append((dx, dy)) or True),
        ):
            res_s = cv_mod.aim_and_cast_reticle(
                rt_shallow, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(shallow_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tr_unhide,
                verify_fish_before_release=True, predictive_lead=False,
                direct_first_move=True, unhide_upward_on_miss=True,
            )
        self.assertEqual(res_s.status, "hit_cast")
        self.assertEqual(sum(dy for _dx, dy in shallow_moves), -240)
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in shallow_logs))

        # (b) Deep cliff persists through streaks 2, 3, 4 -> escalates -240, -375, -562 (total -1177).
        unhide_moves: list[tuple[int, int]] = []
        unhide_logs: list[str] = []
        unhide_rings = iter([
            None,  # streak 1
            None,  # streak 2 -> -240
            None,  # streak 3 -> -375 (50 * 7.5)
            None,  # streak 4 -> -562 (75 * 7.5)
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
        ])
        rt_u = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: f0, sleep=lambda _s: None,
            log=lambda m, **_kw: unhide_logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: unhide_moves.append((dx, dy)) or True),
        ):
            res_u = cv_mod.aim_and_cast_reticle(
                rt_u, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(unhide_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target, ocean_side="right",
                fish_detector=lambda _f: [target], tracker=tr_unhide,
                verify_fish_before_release=True, predictive_lead=False,
                direct_first_move=True, unhide_upward_on_miss=True,
            )
        self.assertEqual(res_u.status, "hit_cast")
        self.assertEqual(sum(dy for _dx, dy in unhide_moves), -(240 + 375 + 562))
        self.assertTrue(all(abs(dy) <= 260 for _dx, dy in unhide_moves))
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in unhide_logs))
        self.assertTrue(any("第 2 次, dy=-375" in m for m in unhide_logs))
        self.assertTrue(any("第 3 次, dy=-562" in m for m in unhide_logs))

        # 2. Mid-aim closed-loop move that loses reticle pulls back 50% instead of pushing further up via unhide.
        high_target = cv_mod.FishShadow(812, 166, 400, 82, (792, 151, 40, 30), 280, False, "ai_fish")
        tr_mid = cv_mod.CoastalAdaptiveTracker()
        tr_mid.record_reticle_gain(4.7, 7.5)
        tr_mid.record_reticle_gain(4.7, 7.5)
        mid_moves: list[tuple[int, int]] = []
        mid_logs: list[str] = []
        mid_frames = iter([f0, f0, f1, f0, f1, f0, f1, f0, f1])
        mid_rings = iter([
            cv_mod.CastReticle("miss", 520, 480, 0.9, 0.4, 8, 50),   # initial -> direct flick
            cv_mod.CastReticle("red", 702, 474, 0.9, 0.8, 0, 100),   # settle #1
            cv_mod.CastReticle("red", 702, 474, 0.9, 0.8, 0, 100),   # settle #2 -> closed-loop move (+dx, -dy)
            None,  # streak 1 after closed-loop move
            None,  # streak 2 -> mid-aim pullback (-dx, +dy), NOT unhide_upward!
            cv_mod.CastReticle("hit", 812, 166, 0.95, 0.97, 0, 195),
            cv_mod.CastReticle("hit", 812, 166, 0.95, 0.97, 0, 195),
        ])
        rt_m = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: next(mid_frames, f1), sleep=lambda _s: None,
            log=lambda m, **_kw: mid_logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: mid_moves.append((dx, dy)) or True),
        ):
            res_m = cv_mod.aim_and_cast_reticle(
                rt_m, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(mid_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=high_target, ocean_side="right",
                fish_detector=lambda _f: [high_target], tracker=tr_mid,
                verify_fish_before_release=True, predictive_lead=False,
                direct_first_move=True, unhide_upward_on_miss=True,
            )
        self.assertEqual(res_m.status, "hit_cast")
        self.assertTrue(any("闭环纠偏后准星丢失，反向限幅回拉" in m for m in mid_logs))
        self.assertFalse(any("疑似被岸边草地遮挡" in m for m in mid_logs))
        # Pullback chunks must move opposite to (+dx, -dy), i.e., dx < 0 and dy > 0.
        self.assertTrue(any(dx < 0 and dy > 0 for dx, dy in mid_moves))

        # 3. confirm_unseen_hit=True (chained cast only): rejects vanished lock AND rejects relocated fish on frame2,
        #    while accepting a steady lock with <=25px drift.
        servo = cv_mod._ReticleServo(tr_unhide, 1.0, flick=True)
        hit_ret = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195)
        miss_ret = cv_mod.CastReticle("miss", 640, 340, 0.90, 0.40, 8, 50)
        reloc_fish = cv_mod.FishShadow(760, 340, 400, 82, (740, 325, 40, 30), 160, False, "ai_fish")  # 120px away!
        rt_c = SimpleNamespace(stopped=False, controller=object(), capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None)

        seq_drop = iter([hit_ret, miss_ret])
        res_drop = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0)),
            now_t=0.0, aim_deadline=4.5, center_nudges_done=0, quality_policy="all",
            runtime=rt_c, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: next(seq_drop), scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
            confirm_unseen_hit=True,
        )
        self.assertIsInstance(res_drop, cv_mod._RecheckContinue)

        # Frame 1: no fish; Frame 2: hit persists, but fish re-appears 120px away (relocated) -> rejects!
        scan_reloc = iter([[], [reloc_fish]])
        seq_hit = iter([hit_ret, hit_ret])
        res_reloc = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0)),
            now_t=0.0, aim_deadline=4.5, center_nudges_done=0, quality_policy="all",
            runtime=rt_c, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: next(seq_hit), scan_fish=lambda _f, _ex, _snap: next(scan_reloc),
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
            confirm_unseen_hit=True,
        )
        self.assertIsInstance(res_reloc, cv_mod._RecheckContinue)

        # Frame 1 & 2: steady lock (10px drift <= 25px), no relocation -> casts!
        seq_ok = iter([hit_ret, cv_mod.CastReticle("hit", 650, 340, 0.95, 0.97, 0, 195)])
        res_ok = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0)),
            now_t=0.0, aim_deadline=4.5, center_nudges_done=0, quality_policy="all",
            runtime=rt_c, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: next(seq_ok), scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
            confirm_unseen_hit=True,
        )
        self.assertIsInstance(res_ok, cv_mod._ExitHitLocked)

        # 4. Cancel pull attempts 4..6 stay strictly outside the player's ~110px min-radius ring:
        #    (near_bank_tx, 300) -> (near_bank_tx, 630) -> (640, 650).
        #    Test both dir=right (near_bank_tx=530) and dir=left (near_bank_tx=750, stalled at x=535).
        for side, start_x, stuck_x, expected_bank_x in (("right", 720, 745, 530), ("left", 380, 535, 750)):
            ev_cp = cv_mod._AimEvidence(last_frame=f0, last_ret=cv_mod.CastReticle("miss", start_x, 500, 0.9, 0.4, 8, 50))
            cp_sums: list[tuple[int, int]] = []
            cp_cur = [0, 0]

            def _cp_move(_c, dx: int, dy: int, **_kw) -> bool:
                cp_cur[0] += dx
                cp_cur[1] += dy
                return True

            def _cp_cap() -> np.ndarray:
                cp_sums.append((cp_cur[0], cp_cur[1]))
                cp_cur[0] = 0
                cp_cur[1] = 0
                return f0

            cp_rings = iter([
                cv_mod.CastReticle("miss", stuck_x, 480, 0.9, 0.4, 8, 50),        # after 0
                cv_mod.CastReticle("miss", stuck_x, 480, 0.9, 0.4, 8, 50),        # after 1
                cv_mod.CastReticle("miss", stuck_x, 480, 0.9, 0.4, 8, 50),        # after 2
                cv_mod.CastReticle("miss", stuck_x, 480, 0.9, 0.4, 8, 50),        # after 3 -> attempt 4 targets (bank, 300)
                cv_mod.CastReticle("miss", stuck_x, 480, 0.9, 0.4, 8, 50),        # after 4 -> attempt 5 targets (bank, 630)
                cv_mod.CastReticle("miss", expected_bank_x, 630, 0.9, 0.4, 8, 50),  # after 5 -> attempt 6 targets (640, 650)
                cv_mod.CastReticle("red", 640, 650, 0.9, 0.8, 0, 100),            # after 6 -> RED on lower center bank!
            ])
            rt_cp = SimpleNamespace(controller=object(), stopped=False, capture=_cp_cap, sleep=lambda _s: None, log=lambda *_a, **_kw: None)
            plan_cp = cv_mod._execute_cancel_pull(
                cv_mod._ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=None),
                runtime=rt_cp, servo=servo, evidence=ev_cp,  # type: ignore[arg-type]
                detect_reticle=lambda _f, _h: next(cp_rings, None),
                move_fn=_cp_move, ocean_side=side, cancel_direction=None,
                verify_fish_before_release=True, quality_policy="all", track_coastal_target=True,
                fast_red_release=False, scaled_cancel_pull=True,
            )
            self.assertIsInstance(plan_cp, cv_mod._ReleaseCancelled)
            assert isinstance(plan_cp, cv_mod._ReleaseCancelled)
            self.assertTrue(plan_cp.on_red)
            bank_sign = 1 if side == "left" else -1
            # Attempt 4 routes diagonally upward over the min-radius ring toward upper bank (bank, 300).
            self.assertGreater(cp_sums[4][0] * bank_sign, 0)
            self.assertLess(cp_sums[4][1], 0)
            # Attempt 5 routes diagonally downward under the min-radius ring toward lower bank (bank, 630).
            self.assertGreater(cp_sums[5][0] * bank_sign, 0)
            self.assertGreater(cp_sums[5][1], 0)
            # Attempt 6 sweeps from (bank, 630) to (640, 650) (centered on player X & deep downward).
            self.assertLess(cp_sums[6][0] * bank_sign, 0)
            self.assertGreater(cp_sums[6][1], 0)

    def test_established_axis_blocks_partial_large_and_upward_closed_loop_after_direct(self) -> None:
        from maapetit.agent.flick_calibration import GainHistory

        rt = SimpleNamespace(
            stopped=False, frame_viewport=None,
            log=lambda *_a, **_kw: None,
        )

        # 1. Established X axis (seeded from disk / >=4 casts) must NOT commit via allow_partial_large
        #    on a messy 5-correction cast, while an unestablished Y axis on the SAME cast still commits.
        tr_mixed = cv_mod.CoastalAdaptiveTracker()
        tr_mixed._gain_history = GainHistory((4.6, None))
        tr_mixed.record_reticle_gain(4.6, 3.2)
        tr_mixed.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_mixed._flick_trial is not None
        tr_mixed.confirm_correction_gain(0, 6.9)  # dirty X candidate during this cast
        tr_mixed.record_reticle_gain(6.9, 6.8, observed=(True, True), confirmed_large=(True, True))
        for _ in range(5):
            tr_mixed._flick_trial.motion(direct=False, probing=False, retry=False)
        tr_mixed.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        assert tr_mixed.reticle_gain is not None
        self.assertAlmostEqual(tr_mixed.reticle_gain[0], 4.6, places=4)
        self.assertGreater(tr_mixed.reticle_gain[1], 3.2 * 1.2)
        self.assertNotIn(0, tr_mixed._correction_gain)  # X candidate rolled back

        # 2. When BOTH axes are established, a 5-correction cast with confirmed_large is skipped completely.
        tr_both = cv_mod.CoastalAdaptiveTracker()
        tr_both._gain_history = GainHistory((4.6, 7.5))
        tr_both.record_reticle_gain(4.6, 7.5)
        tr_both.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_both._flick_trial is not None
        tr_both.record_reticle_gain(6.8, 7.5, observed=(True, False), confirmed_large=(True, False))
        for _ in range(5):
            tr_both._flick_trial.motion(direct=False, probing=False, retry=False)
        tr_both.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        assert tr_both.reticle_gain is not None
        self.assertAlmostEqual(tr_both.reticle_gain[0], 4.6, places=4)

        # 3. On an established axis, direct uses 0.25 weight; once direct observes within tolerance,
        #    later closed-loop steps CANNOT push gain UP (neither regular nor confirmed_large),
        #    while downward closed-loop correction (observed < gain) still works at 0.25 weight.
        tr_steady = cv_mod.CoastalAdaptiveTracker()
        tr_steady._gain_history = GainHistory((4.6, 7.5))
        tr_steady.record_reticle_gain(4.6, 7.5)
        tr_steady.record_reticle_gain(4.6, 7.5)
        tr_steady.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_steady._flick_trial is not None
        servo = cv_mod._ReticleServo(tr_steady, 1.0, flick=True)
        r0 = cv_mod.CastReticle("miss", 500, 400, 0.9, 0.4, 8, 50)
        servo.send_single(object(), r0, 440, 0, move_fn=lambda *_a, **_kw: True)
        r1 = cv_mod.CastReticle("miss", 600, 400, 0.9, 0.4, 8, 50)  # obs=4.4 -> 0.75*4.6 + 0.25*4.4 = 4.55
        servo.calibrate(r1, direct=True)
        self.assertTrue(tr_steady._flick_trial.direct_observed[0])
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        # Regular upward closed-loop step (obs=5.4 > 4.55) is blocked.
        servo.send_single(object(), r1, 162, 0, move_fn=lambda *_a, **_kw: True)
        r2 = cv_mod.CastReticle("miss", 630, 400, 0.9, 0.4, 8, 50)  # obs=5.4
        servo.calibrate(r2, direct=False)
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        # Boundary-damped large upward closed-loop steps (obs=7.5) are also blocked and do not pollute candidates.
        servo.send_single(object(), r2, 150, 0, move_fn=lambda *_a, **_kw: True)
        r3 = cv_mod.CastReticle("miss", 650, 400, 0.9, 0.4, 8, 50)  # obs=7.5
        servo.calibrate(r3, direct=False)
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        self.assertNotIn(0, tr_steady._correction_gain)
        # Downward closed-loop step (obs=4.15 < 4.55) IS allowed at 0.25 weight -> 0.75*4.55 + 0.25*4.15 = 4.45.
        servo.send_single(object(), r3, 166, 0, move_fn=lambda *_a, **_kw: True)
        r4 = cv_mod.CastReticle("miss", 690, 400, 0.9, 0.4, 8, 50)  # obs=4.15
        servo.calibrate(r4, direct=False)
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.45, places=4)

        # 4. Real sensitivity jump (DPI halved: true gain 4.6 -> 8.0) causes direct to fall outside tolerance,
        #    leaving direct_observed[0]=False so two consecutive casts relocate stable gain within +-20% bound.
        tr_dpi = cv_mod.CoastalAdaptiveTracker()
        tr_dpi._gain_history = GainHistory((4.6, 7.5))
        tr_dpi.record_reticle_gain(4.6, 7.5)
        tr_dpi.record_reticle_gain(4.6, 7.5)
        # Seed a clean steady window so cast 1 alone is held as a single outlier, then cast 2 widens to +20%.
        tr_dpi._gain_history.accept(0, 4.6, 4.6)
        tr_dpi._gain_history.accept(0, 4.6, 4.6)
        for cast_idx in range(2):
            tr_dpi.begin_flick(rt, "pond")  # type: ignore[arg-type]
            assert tr_dpi._flick_trial is not None
            servo_dpi = cv_mod._ReticleServo(tr_dpi, 1.0, flick=True)
            servo_dpi.send_single(object(), r0, 480, 0, move_fn=lambda *_a, **_kw: True)
            r_dpi1 = cv_mod.CastReticle("miss", 560, 400, 0.9, 0.4, 8, 50)  # obs=8.0 (outside 4.6*1.35=6.21)
            servo_dpi.calibrate(r_dpi1, direct=True)
            self.assertFalse(tr_dpi._flick_trial.direct_observed[0])
            servo_dpi.send_single(object(), r_dpi1, 240, 0, move_fn=lambda *_a, **_kw: True)
            r_dpi2 = cv_mod.CastReticle("miss", 590, 400, 0.9, 0.4, 8, 50)  # obs=8.0 -> confirms direct candidate!
            servo_dpi.calibrate(r_dpi2, direct=False)
            self.assertTrue(tr_dpi._flick_trial.confirmed_large[0])
            self.assertGreater(tr_dpi._flick_trial.values[0] or 0.0, 7.0)
            tr_dpi.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
            assert tr_dpi.reticle_gain is not None
            if cast_idx == 0:
                self.assertAlmostEqual(tr_dpi.reticle_gain[0], 4.6, places=4)
            else:
                self.assertGreater(tr_dpi.reticle_gain[0], 5.2)
                self.assertLessEqual(tr_dpi.reticle_gain[0], round(4.6 * 1.20, 4))

    def test_r7_review_duplicate_frame_mid_pullback_non_flick_unhide_and_second_scan_deadline(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        ad = SimpleNamespace(release=lambda: None, check=lambda: None)
        fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # R1: Closed-loop move -> duplicate pre-move frame (awaiting_response=True) -> None -> None
        #     must preserve last_move_delta and still execute the 50% opposite pullback.
        high_target = cv_mod.FishShadow(812, 166, 400, 82, (792, 151, 40, 30), 280, False, "ai_fish")
        tr_r1 = cv_mod.CoastalAdaptiveTracker()
        tr_r1.record_reticle_gain(4.7, 7.5)
        tr_r1.record_reticle_gain(4.7, 7.5)
        r1_moves: list[tuple[int, int]] = []
        r1_logs: list[str] = []
        r1_frames = iter([f0, f0, f1, f0, f0, f1, f0, f1, f0, f1])
        r1_rings = iter([
            cv_mod.CastReticle("miss", 520, 480, 0.9, 0.4, 8, 50),  # initial -> direct flick
            cv_mod.CastReticle("red", 702, 474, 0.9, 0.8, 0, 100),  # settle #1 (f1)
            cv_mod.CastReticle("red", 702, 474, 0.9, 0.8, 0, 100),  # settle #2 (f0!=f1) -> closed-loop move (+dx, -dy)
            cv_mod.CastReticle("red", 702, 474, 0.9, 0.8, 0, 100),  # duplicate pre-move frame (f0)! awaiting_response=True
            None,  # streak 1 after real move flew off-screen
            None,  # streak 2 -> MUST still run 50% opposite pullback!
            cv_mod.CastReticle("hit", 812, 166, 0.95, 0.97, 0, 195),
            cv_mod.CastReticle("hit", 812, 166, 0.95, 0.97, 0, 195),
        ])
        r1_ring_idx = [0]
        r1_before_cl = [0]
        r1_after_cl = [0]

        def _r1_detect(*_a, **_kw):
            idx = r1_ring_idx[0]
            r1_ring_idx[0] += 1
            if idx == 2:
                r1_before_cl[0] = len(r1_moves)
            elif idx == 3:
                r1_after_cl[0] = len(r1_moves)
            return next(r1_rings, None)

        rt_r1 = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: next(r1_frames, f1), sleep=lambda _s: None,
            log=lambda m, **_kw: r1_logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: r1_moves.append((dx, dy)) or True),
        ):
            res_r1 = cv_mod.aim_and_cast_reticle(
                rt_r1, ad, SimpleNamespace(detect_cast_reticle=_r1_detect), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=high_target, ocean_side="right",
                fish_detector=lambda _f: [high_target], tracker=tr_r1,
                verify_fish_before_release=True, predictive_lead=False,
                direct_first_move=True, unhide_upward_on_miss=True,
            )
        self.assertEqual(res_r1.status, "hit_cast")
        self.assertTrue(any("闭环纠偏后准星丢失，反向限幅回拉" in m for m in r1_logs))
        cl_chunks = r1_moves[r1_before_cl[0]:r1_after_cl[0]]
        pb_chunks = r1_moves[r1_after_cl[0]:]
        cl_dx = sum(dx for dx, _dy in cl_chunks)
        cl_dy = sum(dy for _dx, dy in cl_chunks)
        pb_dx = sum(dx for dx, _dy in pb_chunks)
        pb_dy = sum(dy for _dx, dy in pb_chunks)
        self.assertGreater(cl_dx, 0)
        self.assertLess(cl_dy, 0)
        self.assertEqual(pb_dx, int(round(-cl_dx * 0.50)))
        self.assertEqual(pb_dy, int(round(-cl_dy * 0.50)))

        # R2: Non-flick (direct_first_move=False) mid-aim reticle loss still triggers legacy -240 upward unhide.
        target_nf = cv_mod.FishShadow(640, 340, 400, 82, (620, 325, 40, 30), 160, False, "ai_fish")
        nf_moves: list[tuple[int, int]] = []
        nf_logs: list[str] = []
        nf_rings = iter([
            cv_mod.CastReticle("miss", 540, 440, 0.9, 0.4, 8, 50),  # reticle_ever_seen=True, moves once
            None,  # streak 1
            None,  # streak 2 -> legacy -240 unhide must still fire when direct_first_move=False!
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
            cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195),
        ])
        rt_nf = SimpleNamespace(
            controller=object(), stopped=False, capture_vertical_scale=1.0,
            capture=lambda: f0, sleep=lambda _s: None,
            log=lambda m, **_kw: nf_logs.append(m), find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("maapetit.agent.fishing_vision.set_left_hold"),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: nf_moves.append((dx, dy)) or True),
        ):
            res_nf = cv_mod.aim_and_cast_reticle(
                rt_nf, ad, SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(nf_rings, None)), fv_stub,  # type: ignore[arg-type]
                mode="strict", initial_target=target_nf, ocean_side="right",
                fish_detector=lambda _f: [target_nf], tracker=cv_mod.CoastalAdaptiveTracker(),
                verify_fish_before_release=True, predictive_lead=False,
                direct_first_move=False, unhide_upward_on_miss=True,
            )
        self.assertEqual(res_nf.status, "hit_cast")
        self.assertIn((0, -240), nf_moves)
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in nf_logs))

        # R3: Chained confirm_unseen_hit second scan_fish crossing aim_deadline must return timeout, not cast!
        servo = cv_mod._ReticleServo(tr_r1, 1.0, flick=True)
        hit_ret = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195)
        clock = [0.0]

        def _sleep_adv(s: float) -> None:
            clock[0] += s

        def _slow_scan(_f, _ex, _snap) -> list[cv_mod.FishShadow]:
            clock[0] += 0.075  # 1st scan: 0.075s; sleep 0.065s -> 0.140s (<0.20s); 2nd scan -> 0.215s (>=0.20s)!
            return []

        rt_dl = SimpleNamespace(stopped=False, controller=object(), capture=lambda: f1, sleep=_sleep_adv, log=lambda *_a, **_kw: None)
        seq_dl = iter([hit_ret, hit_ret])
        res_dl = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target_nf, 0.0)),
            now_t=0.0, aim_deadline=0.20, center_nudges_done=0, quality_policy="all",
            runtime=rt_dl, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: next(seq_dl), scan_fish=_slow_scan,
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: clock[0],
            confirm_unseen_hit=True,
        )
        self.assertIsInstance(res_dl, cv_mod._ExitNeedCancelPull)
        assert isinstance(res_dl, cv_mod._ExitNeedCancelPull)
        self.assertEqual(res_dl.reason, "timeout")


if __name__ == "__main__":
    unittest.main()
