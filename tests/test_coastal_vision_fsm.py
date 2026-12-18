from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maapetit.agent import coastal_vision as cv_mod
from maapetit.agent import fishing_vision as fv_mod


def _ret(state: str, cx: int, cy: int) -> cv_mod.CastReticle:
    if state == "hit":
        return cv_mod.CastReticle("hit", cx, cy, 0.95, 0.97, 0, 195)
    if state == "red":
        return cv_mod.CastReticle("red", cx, cy, 0.9, 0.8, 0, 100)
    return cv_mod.CastReticle("miss", cx, cy, 0.9, 0.4, 8, 50)


def _fish(cx: int, cy: int, *, dist: int = 160, is_gold: bool = False) -> cv_mod.FishShadow:
    return cv_mod.FishShadow(
        cx, cy, 400, 82, (cx - 20, cy - 15, 40, 30), dist, is_gold, "ai_gold" if is_gold else "ai_fish",
    )


def _tracker(gx: float, gy: float, *, samples: int = 2) -> cv_mod.CoastalAdaptiveTracker:
    tr = cv_mod.CoastalAdaptiveTracker()
    for _ in range(samples):
        tr.record_reticle_gain(gx, gy)
    return tr


def _aim_rt(capture, *, logs: list[str] | None = None, sleep=None, viewport=None) -> SimpleNamespace:
    return SimpleNamespace(
        controller=object(),
        stopped=False,
        capture_vertical_scale=1.0,
        frame_viewport=viewport,
        capture=capture,
        sleep=sleep if sleep is not None else (lambda _s: None),
        log=(lambda m, **_kw: logs.append(m)) if logs is not None else (lambda *_a, **_kw: None),
        find_text=lambda *_a, **_kw: None,
    )


def _run_aim(
    rt: SimpleNamespace,
    detect_reticle,
    target: cv_mod.FishShadow,
    *,
    tracker: cv_mod.CoastalAdaptiveTracker,
    ocean_side: str = "right",
    verify: bool = True,
    direct: bool = True,
    unhide: bool = False,
    move_fn=None,
    timeout_s: float = 4.5,
    fish_detector=None,
) -> tuple[cv_mod.AimResult, list[tuple[int, int]]]:
    ad = SimpleNamespace(release=lambda: None, check=lambda: None)
    fv_stub = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
    moves: list[tuple[int, int]] = []
    cam_side = move_fn if move_fn is not None else (lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True)
    with (
        patch("maapetit.agent.fishing_vision.set_left_hold"),
        patch("maapetit.agent.navigation.controller.relative_camera", side_effect=cam_side),
    ):
        res = cv_mod.aim_and_cast_reticle(
            rt, ad, SimpleNamespace(detect_cast_reticle=detect_reticle), fv_stub,  # type: ignore[arg-type]
            mode="strict",
            timeout_s=timeout_s,
            initial_target=target,
            ocean_side=ocean_side,
            fish_detector=fish_detector if fish_detector is not None else (lambda _f: [target]),
            tracker=tracker,
            verify_fish_before_release=verify,
            predictive_lead=False,
            direct_first_move=direct,
            unhide_upward_on_miss=unhide,
        )
    return res, moves


def _run_cancel_pull(
    servo: cv_mod._ReticleServo,
    start_ret: cv_mod.CastReticle | None,
    detect_reticle,
    *,
    frame: np.ndarray,
    ocean_side: str | None = "left",
    cancel_direction: str | None = None,
    reason: str = "timeout",
    abort_triggered: bool = False,
    fast_red_release: bool = False,
    scaled_cancel_pull: bool = True,
    verify: bool = True,
    move_fn=None,
) -> tuple[cv_mod._ReleasePlan, list[tuple[int, int]], list[tuple[int, int]], list[str]]:
    logs: list[str] = []
    all_moves: list[tuple[int, int]] = []
    attempt_sums: list[tuple[int, int]] = []
    cur_sum = [0, 0]

    def _rec_move(c, dx: int, dy: int, **kw):
        ok = True if move_fn is None else move_fn(c, dx, dy, **kw)
        all_moves.append((dx, dy))
        cur_sum[0] += dx
        cur_sum[1] += dy
        return ok

    def _cap() -> np.ndarray:
        attempt_sums.append((cur_sum[0], cur_sum[1]))
        cur_sum[0] = 0
        cur_sum[1] = 0
        return frame

    rt = SimpleNamespace(
        controller=object(), stopped=False, capture=_cap, sleep=lambda _s: None,
        log=lambda m, **_kw: logs.append(m),
    )
    plan = cv_mod._execute_cancel_pull(
        cv_mod._ExitNeedCancelPull(reason=reason, abort_triggered=abort_triggered, target=None),
        runtime=rt, servo=servo, evidence=cv_mod._AimEvidence(last_frame=frame, last_ret=start_ret),  # type: ignore[arg-type]
        detect_reticle=detect_reticle, move_fn=_rec_move,
        ocean_side=ocean_side, cancel_direction=cancel_direction,
        verify_fish_before_release=verify, quality_policy="all", track_coastal_target=True,
        fast_red_release=fast_red_release, scaled_cancel_pull=scaled_cancel_pull,
    )
    return plan, attempt_sums, all_moves, logs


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
        f1 = np.full((720, 1280, 3), 20, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
        f3 = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frames = iter([f1, f1, f2, f3, f3])
        rings = iter([_ret("miss", 640, 480), _ret("miss", 640, 360), _ret("miss", 640, 348), _ret("hit", 640, 180)])
        sleeps: list[float] = []
        logs: list[str] = []
        rt = _aim_rt(lambda: next(frames, f3), logs=logs, sleep=sleeps.append)
        res, _ = _run_aim(
            rt, lambda *_a, **_kw: next(rings, None), _fish(640, 180, dist=280),
            tracker=_tracker(3.5, 3.5, samples=1), ocean_side="left", verify=False,
        )
        self.assertEqual(res.status, "hit_cast")
        self.assertAlmostEqual(sleeps[0], 0.20, places=3)
        settle_logs = [m for m in logs if m.startswith("首段复测：")]
        self.assertEqual(len(settle_logs), 2)
        self.assertTrue(settle_logs[1].endswith("结束观察。"))

    def test_cancel_pull_fast_red_and_down_direction_scaling(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        servo = cv_mod._ReticleServo(_tracker(6.0, 7.2, samples=1), 1.0, flick=True)

        # 1. Already on red -> fast_red_release returns immediately without dragging.
        plan_fast, _, fast_moves, _ = _run_cancel_pull(
            servo, _ret("red", 640, 300), lambda *_a: None,
            frame=frame, ocean_side="left", cancel_direction="down",
            reason="out_of_range", fast_red_release=True, scaled_cancel_pull=False,
        )
        self.assertEqual(plan_fast, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertEqual(fast_moves, [])

        # 2. cancel_direction="down" scales down pull (130 * 7.2 = 936), pulls near bank on attempt 4,
        #    and crosses past initial X to opposite bank on attempt 5 (both visible and blind).
        vis_rings = iter([
            _ret("miss", 520, 420), _ret("miss", 520, 420), _ret("miss", 520, 420),
            _ret("miss", 380, 480), _ret("red", 660, 560),
        ])
        plan_down, _, down_moves, _ = _run_cancel_pull(
            servo, _ret("miss", 520, 260), lambda _f, _h: next(vis_rings, None),
            frame=frame, ocean_side=None, cancel_direction="down", reason="timeout",
        )
        self.assertEqual(plan_down, cv_mod._ReleaseCancelled(reason="timeout", on_red=True, target=None))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in down_moves))
        self.assertGreater(sum(dx for dx, _ in down_moves), 700)
        self.assertEqual(sum(dy for _, dy in down_moves), 936 * 5)

        blind_rings = iter([None, None, None, None, _ret("red", 660, 560)])
        plan_blind, _, blind_moves, _ = _run_cancel_pull(
            servo, _ret("miss", 520, 260), lambda _f, _h: next(blind_rings, None),
            frame=frame, ocean_side=None, cancel_direction="down", reason="no_reticle",
        )
        self.assertEqual(plan_blind, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in blind_moves))
        self.assertGreater(sum(dx for dx, _ in blind_moves), 700)

        # 3. Partial chunk send failure on attempt 4: blind attempt 5 compensates ONLY succeeded chunks.
        part_ok: list[tuple[int, bool]] = []
        neg_seen = [0]

        def _part_move(_c, dx: int, _dy: int, **_kw) -> bool:
            if dx < 0:
                neg_seen[0] += 1
                ok = neg_seen[0] <= 2  # only first 2 of 4 chunks (-420 total) succeed
                part_ok.append((dx, ok))
                return ok
            part_ok.append((dx, True))
            return True

        part_rings = iter([None, None, None, None, _ret("red", 660, 560)])
        plan_part, _, _, _ = _run_cancel_pull(
            servo, _ret("miss", 520, 260), lambda _f, _h: next(part_rings, None),
            frame=frame, ocean_side=None, cancel_direction="down", reason="no_reticle", move_fn=_part_move,
        )
        self.assertEqual(plan_part, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertEqual(sum(dx for dx, ok in part_ok if ok), 840)

    def test_cancel_pull_ocean_side_waypoints_and_blind_fallback(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        servo = cv_mod._ReticleServo(_tracker(6.0, 7.2, samples=1), 1.0, flick=True)

        # 1. ocean_side="left" scales drag beyond 480/260 into bounded chunks (visible and blind).
        plan_side, _, side_moves, _ = _run_cancel_pull(
            servo, _ret("miss", 420, 260), lambda *_a: _ret("red", 960, 560),
            frame=frame, ocean_side="left", reason="timeout",
        )
        self.assertEqual(plan_side, cv_mod._ReleaseCancelled(reason="timeout", on_red=True, target=None))
        self.assertEqual(sum(dx for dx, _ in side_moves), 1560)
        self.assertEqual(sum(dy for _, dy in side_moves), 1080)
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in side_moves))

        plan_b1, _, b1_moves, _ = _run_cancel_pull(
            servo, None, lambda *_a: _ret("red", 960, 560),
            frame=frame, ocean_side="left", reason="no_reticle",
        )
        self.assertEqual(plan_b1, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertEqual(sum(dx for dx, _ in b1_moves), 720)
        self.assertEqual(sum(dy for _, dy in b1_moves), 648)
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in b1_moves))

        # 2. Multi-pond fallback: wet far bank (0..1) -> attempt 2 pulls back to near bank (750, 500).
        pond_rings = iter([_ret("miss", 960, 560), _ret("miss", 960, 560), _ret("red", 750, 500)])
        plan_pond, pond_sums, _, _ = _run_cancel_pull(
            servo, _ret("miss", 420, 260), lambda _f, _h: next(pond_rings, None),
            frame=frame, ocean_side="left", reason="out_of_range",
        )
        self.assertEqual(plan_pond, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertEqual(len(pond_sums), 3)
        self.assertLess(pond_sums[2][0], -1000)
        self.assertLess(pond_sums[2][1], -300)

        # 3. Full 7-attempt blind fallback: +dx (0..2), straight down (3..4), -dx (5), straight down (6).
        blind_all = iter([None, None, None, None, None, None, _ret("red", 640, 520)])
        plan_ball, ball_sums, _, _ = _run_cancel_pull(
            servo, None, lambda _f, _h: next(blind_all, None),
            frame=frame, ocean_side="left", reason="no_reticle",
        )
        self.assertEqual(plan_ball, cv_mod._ReleaseCancelled(reason="no_reticle", on_red=True, target=None))
        self.assertEqual(len(ball_sums), 7)
        self.assertGreater(ball_sums[0][0], 0)
        self.assertEqual(ball_sums[3][0], 0)
        self.assertLess(ball_sums[5][0], 0)
        self.assertEqual(ball_sums[6][0], 0)
        self.assertGreater(ball_sums[6][1], 0)

        # 4. Final attempt from near player bank (660, 520) pulls to lower center (640, 650), not far_land 980.
        mp_rings = iter([
            _ret("miss", 900, 550), _ret("miss", 940, 560), _ret("miss", 760, 505),
            _ret("miss", 720, 505), _ret("miss", 660, 515), _ret("miss", 660, 520), _ret("red", 640, 650),
        ])
        plan_mp, mp_sums, _, mp_logs = _run_cancel_pull(
            servo, _ret("miss", 520, 420), lambda _f, _h: next(mp_rings, None),
            frame=frame, ocean_side="left", reason="out_of_range", fast_red_release=True,
        )
        self.assertEqual(plan_mp, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertGreater(mp_sums[0][0], 0)
        self.assertLess(mp_sums[6][0], 0)
        self.assertGreater(mp_sums[6][1], 0)
        self.assertTrue(any("取消回拉命中红区" in m and "dir=left" in m and "alt=" not in m for m in mp_logs))

        # 5. Attempts 4..6 stay outside the ~110px player min-radius ring for both right and left sides:
        #    (near_bank_tx, 300) -> (near_bank_tx, 630) -> (640, 650).
        for side, start_x, stuck_x, bank_x in (("right", 720, 745, 530), ("left", 380, 535, 750)):
            rings = iter([
                _ret("miss", stuck_x, 480), _ret("miss", stuck_x, 480), _ret("miss", stuck_x, 480),
                _ret("miss", stuck_x, 480), _ret("miss", stuck_x, 480), _ret("miss", bank_x, 630),
                _ret("red", 640, 650),
            ])
            plan_cp, cp_sums, _, _ = _run_cancel_pull(
                servo, _ret("miss", start_x, 500), lambda _f, _h: next(rings, None),
                frame=frame, ocean_side=side, reason="timeout",
            )
            self.assertEqual(plan_cp, cv_mod._ReleaseCancelled(reason="timeout", on_red=True, target=None))
            bank_sign = 1 if side == "left" else -1
            self.assertGreater(cp_sums[4][0] * bank_sign, 0)
            self.assertLess(cp_sums[4][1], 0)
            self.assertGreater(cp_sums[5][0] * bank_sign, 0)
            self.assertGreater(cp_sums[5][1], 0)
            self.assertLess(cp_sums[6][0] * bank_sign, 0)
            self.assertGreater(cp_sums[6][1], 0)

    def test_confirm_verified_hit_unseen_lock_post_nudge_reuse_and_chained_confirm(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        target = _fish(640, 340, dist=180)
        servo = cv_mod._ReticleServo(_tracker(4.0, 4.0, samples=1), 1.0, flick=True)
        hit_ret = _ret("hit", 640, 340)
        phase_t = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(target, 0.0))

        # 1. Non-chained unseen fish + stable solid lock casts immediately with zero sleep and logs cov/tr.
        sleeps1: list[float] = []
        logs1: list[str] = []
        res_unseen = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=phase_t, now_t=0.0, aim_deadline=4.5, center_nudges_done=0,
            quality_policy="all", runtime=_aim_rt(lambda: f0, logs=logs1, sleep=sleeps1.append),  # type: ignore[arg-type]
            servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),
            detect_reticle=lambda _f, _h: hit_ret, scan_fish=lambda _f, _ex, _snap: [],
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
        )
        self.assertIsInstance(res_unseen, cv_mod._ExitHitLocked)
        self.assertEqual(sleeps1, [])
        self.assertTrue(any("cov=0.97, tr=0" in m for m in logs1))

        # 2. reuse_frame skips duplicate capture/detect_reticle while running abort_check and scan_fish,
        #    and checks unseen-fish drift against pre-nudge anchor (rejecting jumps and missing anchor).
        cap_c, det_c, scan_c, abort_c = [0], [0], [0], [0]
        rt2 = _aim_rt(lambda: (cap_c.__setitem__(0, cap_c[0] + 1), f1)[1])
        res_reuse = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=phase_t, now_t=0.0, aim_deadline=4.5, center_nudges_done=1,
            quality_policy="all", runtime=rt2, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
            detect_reticle=lambda _f, _h: (det_c.__setitem__(0, det_c[0] + 1), hit_ret)[1],
            scan_fish=lambda _f, _ex, _snap: (scan_c.__setitem__(0, scan_c[0] + 1), [target])[1],
            abort_check=lambda _f, _r: (abort_c.__setitem__(0, abort_c[0] + 1), None)[1],
            move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
            reuse_frame=f1, reuse_anchor_xy=(615, 340),
        )
        self.assertIsInstance(res_reuse, cv_mod._ExitHitLocked)
        self.assertEqual((cap_c[0], det_c[0], scan_c[0], abort_c[0]), (0, 0, 1, 1))

        gold_phase = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(_fish(650, 340, is_gold=True), 0.0))
        for ret_chk, policy, anchor, expected in (
            (_ret("hit", 780, 340), "gold_only", (610, 340), cv_mod._RecheckContinue),  # 170px jump rejected
            (_ret("hit", 635, 340), "gold_only", (610, 340), cv_mod._ExitHitLocked),    # 25px normal nudge accepted
            (_ret("hit", 635, 340), "all", None, cv_mod._RecheckContinue),              # missing anchor rejected
        ):
            res_chk = cv_mod._confirm_verified_hit(
                ret=ret_chk, phase=gold_phase, now_t=0.0, aim_deadline=4.5, center_nudges_done=1,
                quality_policy=policy, runtime=rt2, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
                detect_reticle=lambda _f, _h, r=ret_chk: r, scan_fish=lambda _f, _ex, _snap: [],
                abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
                reuse_frame=f1, reuse_anchor_xy=anchor,
            )
            self.assertIsInstance(res_chk, expected)

        # 3. End-to-end post-nudge capture reuse: fresh frame takes 4 captures, duplicate takes 5, 37px skips nudge.
        off_target = _fish(650, 340)
        fresh_cnt = [0]
        fresh_caps = iter([f0, f0, f0, f1])
        fresh_rings = iter([_ret("hit", 610, 340), _ret("hit", 610, 340), _ret("hit", 635, 340)])
        res_a, _ = _run_aim(
            _aim_rt(lambda: (fresh_cnt.__setitem__(0, fresh_cnt[0] + 1), next(fresh_caps, f1))[1]),
            lambda *_a, **_kw: next(fresh_rings, None), off_target, tracker=_tracker(5.0, 5.0),
        )
        self.assertEqual((res_a.status, fresh_cnt[0]), ("hit_cast", 4))

        dup_cnt = [0]
        dup_caps = iter([f0, f0, f0, f0, f1])
        dup_rings = iter([_ret("hit", 610, 340), _ret("hit", 610, 340), _ret("hit", 610, 340), _ret("hit", 635, 340)])
        res_b, _ = _run_aim(
            _aim_rt(lambda: (dup_cnt.__setitem__(0, dup_cnt[0] + 1), next(dup_caps, f1))[1]),
            lambda *_a, **_kw: next(dup_rings, None), off_target, tracker=_tracker(5.0, 5.0),
        )
        self.assertEqual((res_b.status, dup_cnt[0]), ("hit_cast", 5))

        rings_37 = iter([_ret("hit", 613, 340), _ret("hit", 613, 340)])  # 37px < 38px threshold
        res_c, moves_37 = _run_aim(
            _aim_rt(lambda: f0), lambda *_a, **_kw: next(rings_37, None), off_target, tracker=_tracker(5.0, 5.0),
        )
        self.assertEqual((res_c.status, moves_37), ("hit_cast", []))

        # 4. Chained confirm_unseen_hit=True: rejects dropped lock, relocated fish, and second-scan deadline overrun,
        #    while accepting a steady lock with <=25px drift.
        rt_c = _aim_rt(lambda: f1)
        reloc_fish = _fish(760, 340)
        for seq_r, seq_f, expected in (
            ([hit_ret, _ret("miss", 640, 340)], [[], []], cv_mod._RecheckContinue),
            ([hit_ret, hit_ret], [[], [reloc_fish]], cv_mod._RecheckContinue),
            ([hit_ret, _ret("hit", 650, 340)], [[], []], cv_mod._ExitHitLocked),
        ):
            it_r, it_f = iter(seq_r), iter(seq_f)
            res_ch = cv_mod._confirm_verified_hit(
                ret=hit_ret, phase=phase_t, now_t=0.0, aim_deadline=4.5, center_nudges_done=0,
                quality_policy="all", runtime=rt_c, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),  # type: ignore[arg-type]
                detect_reticle=lambda _f, _h, r=it_r: next(r), scan_fish=lambda _f, _ex, _snap, s=it_f: next(s),
                abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
                confirm_unseen_hit=True,
            )
            self.assertIsInstance(res_ch, expected)

        # Second scan_fish crossing aim_deadline (75ms + 65ms + 75ms = 215ms >= 200ms) returns timeout, not cast.
        clock = [0.0]

        def _slow_scan(_f, _ex, _snap) -> list[cv_mod.FishShadow]:
            clock[0] += 0.075
            return []

        seq_dl = iter([hit_ret, hit_ret])
        res_dl = cv_mod._confirm_verified_hit(
            ret=hit_ret, phase=phase_t, now_t=0.0, aim_deadline=0.20, center_nudges_done=0,
            quality_policy="all", runtime=_aim_rt(lambda: f1, sleep=lambda s: clock.__setitem__(0, clock[0] + s)),  # type: ignore[arg-type]
            servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0),
            detect_reticle=lambda _f, _h: next(seq_dl), scan_fish=_slow_scan,
            abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: clock[0],
            confirm_unseen_hit=True,
        )
        self.assertEqual(res_dl, cv_mod._ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=phase_t.target))

    def test_fast_settle_exit_preserves_overshoot_flag_and_stale_red_disables_fast_release(self) -> None:
        # 1. Far overshoot with 12px drift on sample 2 exits fast AND preserves flick_overran=True.
        f1 = np.full((720, 1280, 3), 10, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 30, dtype=np.uint8)
        f3 = np.full((720, 1280, 3), 50, dtype=np.uint8)
        frames = iter([f1, f1, f2, f3, f3])
        target = _fish(640, 340)
        tracker = _tracker(3.5, 3.5, samples=1)
        rings = iter([_ret("miss", 400, 340), _ret("miss", 700, 340), _ret("miss", 712, 340), _ret("hit", 640, 340)])
        res, _ = _run_aim(
            _aim_rt(lambda: next(frames, f3)), lambda *_a, **_kw: next(rings, None),
            target, tracker=tracker, verify=False,
        )
        self.assertEqual(res.status, "hit_cast")
        self.assertTrue(tracker.flick_overran)

        # 2. Timeout / main-loop re-entry after moving off red: duplicate pre-move frame keeps
        #    fast_red_release=False; fresh `miss` updates last_ret; fresh `red` safely enables fast release.
        clock = [0.0]
        cancel_kwargs: list[dict[str, object]] = []
        cancel_states: list[str | None] = []

        def _fake_cancel(*_a, **kw):
            cancel_kwargs.append(dict(kw))
            last_r = getattr(kw.get("evidence"), "last_ret", None)
            cancel_states.append(None if last_r is None else str(last_r.state))
            return cv_mod._ReleaseCancelled(reason="timeout", on_red=False, target=None)

        for cap_list, ring_fn, step_sleep, exp_fast, exp_state in (
            ([f1, f1], lambda *_a, **_kw: _ret("red", 500, 340), False, False, None),
            ([f1, f1, f2], lambda *_a, _it=iter([_ret("red", 500, 340), _ret("miss", 620, 340)]), **_kw: next(_it, None), False, None, "miss"),
            ([f1, f1, f2], lambda *_a, **_kw: _ret("red", 500, 340), False, True, "red"),
            ([f1], lambda *_a, **_kw: _ret("red", 500, 340), True, False, None),
        ):
            clock[0] = 0.0
            cancel_kwargs.clear()
            cancel_states.clear()
            caps_seen = [0]
            cap_it = iter(cap_list)

            def _cap(it=cap_it, last=cap_list[-1], cnt=caps_seen) -> np.ndarray:
                cnt[0] += 1
                return next(it, last)

            sleep_fn = (lambda s: clock.__setitem__(0, clock[0] + s)) if step_sleep else (lambda s: clock.__setitem__(0, clock[0] + s + 10.0))
            with (
                patch("maapetit.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
                patch.object(cv_mod, "_execute_cancel_pull", side_effect=_fake_cancel),
                patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f1, cancel_reason="timeout")),
            ):
                _run_aim(
                    _aim_rt(_cap, sleep=sleep_fn), ring_fn, target,
                    tracker=cv_mod.CoastalAdaptiveTracker(), verify=False,
                )
            self.assertEqual(len(cancel_kwargs), 1)
            self.assertTrue(cancel_kwargs[0]["scaled_cancel_pull"])
            if exp_fast is not None:
                self.assertEqual(cancel_kwargs[0]["fast_red_release"], exp_fast)
            if exp_state is not None:
                self.assertEqual(cancel_states[0], exp_state)
            if step_sleep:
                self.assertGreaterEqual(caps_seen[0], 3)

        # 3. Timed-stop abort on flick with stale red must NOT short-circuit on_red=True;
        #    non-flick (`scaled_cancel_pull=False`) preserves legacy short-circuit.
        servo_abort = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        plan_flick, _, abort_moves, _ = _run_cancel_pull(
            servo_abort, _ret("red", 500, 340), lambda _f, _h: _ret("miss", 620, 340),
            frame=f1, ocean_side="right", reason="duration_reached",
            abort_triggered=True, fast_red_release=False, scaled_cancel_pull=True, verify=False,
        )
        self.assertEqual(plan_flick, cv_mod._ReleaseCancelled(reason="duration_reached", on_red=False, target=None))
        self.assertGreater(len(abort_moves), 0)

        plan_non_flick, _, _, _ = _run_cancel_pull(
            servo_abort, _ret("red", 500, 340), lambda _f, _h: _ret("miss", 620, 340),
            frame=f1, ocean_side="right", reason="duration_reached",
            abort_triggered=True, fast_red_release=False, scaled_cancel_pull=False, verify=False,
        )
        self.assertEqual(plan_non_flick, cv_mod._ReleaseCancelled(reason="duration_reached", on_red=True, target=None))

    def test_persistent_red_stuck_counts_five_stalled_moves_and_resets_on_progress_or_missing(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = _fish(900, 340, dist=260)

        def _run(seq: list[cv_mod.CastReticle | None]) -> tuple[cv_mod.AimResult, list[str]]:
            rings, logs, idx = iter(seq), [], [0]

            def _cap() -> np.ndarray:
                idx[0] += 1
                return np.full((720, 1280, 3), idx[0] % 200, dtype=np.uint8)

            with (
                patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None)),
                patch.object(cv_mod, "_settle_cancelled_release", side_effect=lambda plan, **_kw: cv_mod.AimResult("cancelled", frame, cancel_reason=plan.reason)),
            ):
                res, _ = _run_aim(
                    _aim_rt(_cap, logs=logs), lambda *_a, **_kw: next(rings, None),
                    target, tracker=_tracker(3.5, 3.5, samples=1), verify=False,
                )
            return res, logs

        base: list[cv_mod.CastReticle | None] = [
            _ret("miss", 500, 340), _ret("red", 620, 340), _ret("red", 620, 340),
            _ret("red", 630, 340), _ret("red", 640, 340), _ret("red", 650, 340), _ret("red", 660, 340),
        ]
        # 1. Baseline red + 5 stalled closed-loop red observations -> early out_of_range.
        res1, logs1 = _run([*base, _ret("red", 670, 340)])
        self.assertEqual((res1.status, res1.cancel_reason), ("cancelled", "out_of_range"))
        self.assertTrue(any("不可抛红区" in m for m in logs1))

        # 2. Missing frame resets counter.
        res2, logs2 = _run([*base, None, _ret("red", 670, 340), _ret("hit", 900, 340)])
        self.assertEqual(res2.status, "hit_cast")
        self.assertFalse(any("不可抛红区" in m for m in logs2))

        # 3. Normal progress (>=18px) resets counter.
        res3, logs3 = _run([*base, _ret("red", 690, 340), _ret("red", 700, 340), _ret("hit", 900, 340)])
        self.assertEqual(res3.status, "hit_cast")
        self.assertFalse(any("不可抛红区" in m for m in logs3))

    def test_flick_lost_reticle_pullbacks_unhide_ramp_and_non_flick_unhide(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)

        # 1. High-gain post-flick lost reticle scales & splits up to 2 pullbacks and takes priority
        #    over unhide_upward_on_miss=True.
        t_high = _fish(860, 200, dist=260)
        logs1: list[str] = []
        rings1 = iter([_ret("miss", 500, 420), None, None, None, None, _ret("hit", 855, 205), _ret("hit", 855, 205)])
        res1, moves1 = _run_aim(
            _aim_rt(lambda: f0, logs=logs1), lambda *_a, **_kw: next(rings1, None),
            t_high, tracker=_tracker(6.5, 7.5), unhide=True,
        )
        self.assertEqual(res1.status, "hit_cast")
        self.assertTrue(any("第 1 次自适应限幅回拉" in m for m in logs1))
        self.assertTrue(any("第 2 次自适应限幅回拉" in m for m in logs1))
        self.assertFalse(any("疑似被岸边草地遮挡" in m for m in logs1))
        self.assertTrue(all(abs(dx) <= 460 and abs(dy) <= 260 for dx, dy in moves1))
        self.assertLess(sum(dx for dx, _ in moves1 if dx < 0), -1200)
        self.assertGreater(sum(dy for _, dy in moves1 if dy > 0), 900)

        # 2. Partial first-move send failure scales pullback ONLY by actually sent chunks
        #    (and skips pullback completely when the very first chunk fails).
        t_part = _fish(860, 340, dist=260)
        logs_a: list[str] = []
        rings_a = iter([_ret("miss", 500, 340), None, None, None, None, None, None])
        with (
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled("no_reticle", False, None)),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f0, cancel_reason="no_reticle")),
        ):
            _run_aim(
                _aim_rt(lambda: f0, logs=logs_a), lambda *_a, **_kw: next(rings_a, None),
                t_part, tracker=_tracker(6.0, 6.0), verify=False, move_fn=lambda *_a, **_kw: False,
            )
        self.assertFalse(any("限幅回拉" in m for m in logs_a))

        calls_b, moves_b = [0], []

        def _move_b(_c, dx: int, dy: int, **_kw) -> bool:
            calls_b[0] += 1
            if calls_b[0] == 2:
                return False  # fail 2nd chunk of first flick
            moves_b.append((dx, dy))
            return True

        rings_b = iter([_ret("miss", 500, 340), None, None, None, None, _ret("hit", 855, 340)])
        res_b, _ = _run_aim(
            _aim_rt(lambda: f0), lambda *_a, **_kw: next(rings_b, None),
            t_part, tracker=_tracker(6.0, 6.0), verify=False, move_fn=_move_b,
        )
        self.assertEqual(res_b.status, "hit_cast")
        pb_dx_b = sum(dx for dx, _ in moves_b if dx < 0)
        self.assertGreaterEqual(pb_dx_b, -460)
        self.assertLess(pb_dx_b, 0)

        # 2b. Pure horizontal post-flick loss pulls back purely horizontally (dx < 0, dy == 0)
        #     and recovers to a 30px-offset hit that skips center nudge.
        logs_h: list[str] = []
        rings_h = iter([_ret("miss", 500, 325), None, None, _ret("hit", 750, 325), _ret("hit", 750, 325)])
        res_h, moves_h = _run_aim(
            _aim_rt(lambda: f0, logs=logs_h), lambda *_a, **_kw: next(rings_h, None),
            _fish(780, 325, dist=160), tracker=_tracker(3.3, 3.3), unhide=True,
        )
        self.assertEqual(res_h.status, "hit_cast")
        self.assertTrue(any(dx < 0 and dy == 0 for dx, dy in moves_h))
        self.assertTrue(any("限幅回拉" in m for m in logs_h))
        self.assertFalse(any("抛竿前收心" in m for m in logs_h))

        # 3. Opening no_reticle at gain_y=7.5 ramps unhide progressively: -240 -> -375 -> -562 (chunks <=260).
        t_center = _fish(640, 340)
        tr_u = _tracker(4.7, 7.5)
        logs_sh: list[str] = []
        rings_sh = iter([None, None, _ret("hit", 640, 340), _ret("hit", 640, 340)])
        res_sh, moves_sh = _run_aim(
            _aim_rt(lambda: f0, logs=logs_sh), lambda *_a, **_kw: next(rings_sh, None),
            t_center, tracker=tr_u, unhide=True,
        )
        self.assertEqual(res_sh.status, "hit_cast")
        self.assertEqual(sum(dy for _, dy in moves_sh), -240)
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in logs_sh))

        logs_dp: list[str] = []
        rings_dp = iter([None, None, None, None, _ret("hit", 640, 340), _ret("hit", 640, 340)])
        res_dp, moves_dp = _run_aim(
            _aim_rt(lambda: f0, logs=logs_dp), lambda *_a, **_kw: next(rings_dp, None),
            t_center, tracker=tr_u, unhide=True,
        )
        self.assertEqual(res_dp.status, "hit_cast")
        self.assertEqual(sum(dy for _, dy in moves_dp), -(240 + 375 + 562))
        self.assertTrue(all(abs(dy) <= 260 for _, dy in moves_dp))
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in logs_dp))
        self.assertTrue(any("第 2 次, dy=-375" in m for m in logs_dp))
        self.assertTrue(any("第 3 次, dy=-562" in m for m in logs_dp))

        # 4. Closed-loop move -> duplicate pre-move frame (awaiting_response=True) -> None -> None
        #    preserves last_move_delta and executes the exact 50% opposite pullback (not grass unhide).
        high_target = _fish(812, 166, dist=280)
        mid_moves: list[tuple[int, int]] = []
        mid_logs: list[str] = []
        mid_frames = iter([f0, f0, f1, f0, f0, f1, f0, f1, f0, f1])
        mid_rings = iter([
            _ret("miss", 520, 480), _ret("red", 702, 474), _ret("red", 702, 474),
            _ret("red", 702, 474), None, None, _ret("hit", 812, 166), _ret("hit", 812, 166),
        ])
        ring_idx, before_cl, after_cl = [0], [0], [0]

        def _mid_detect(*_a, **_kw):
            idx = ring_idx[0]
            ring_idx[0] += 1
            if idx == 2:
                before_cl[0] = len(mid_moves)
            elif idx == 3:
                after_cl[0] = len(mid_moves)
            return next(mid_rings, None)

        res_mid, _ = _run_aim(
            _aim_rt(lambda: next(mid_frames, f1), logs=mid_logs), _mid_detect,
            high_target, tracker=_tracker(4.7, 7.5), unhide=True,
            move_fn=lambda _c, dx, dy, **_kw: mid_moves.append((dx, dy)) or True,
        )
        self.assertEqual(res_mid.status, "hit_cast")
        self.assertTrue(any("闭环纠偏后准星丢失，反向限幅回拉" in m for m in mid_logs))
        self.assertFalse(any("疑似被岸边草地遮挡" in m for m in mid_logs))
        cl_dx = sum(dx for dx, _ in mid_moves[before_cl[0]:after_cl[0]])
        cl_dy = sum(dy for _, dy in mid_moves[before_cl[0]:after_cl[0]])
        pb_dx = sum(dx for dx, _ in mid_moves[after_cl[0]:])
        pb_dy = sum(dy for _, dy in mid_moves[after_cl[0]:])
        self.assertGreater(cl_dx, 0)
        self.assertLess(cl_dy, 0)
        self.assertEqual((pb_dx, pb_dy), (int(round(-cl_dx * 0.50)), int(round(-cl_dy * 0.50))))

        # 5. Non-flick (direct_first_move=False) mid-aim reticle loss still triggers legacy -240 upward unhide.
        nf_logs: list[str] = []
        nf_rings = iter([_ret("miss", 540, 440), None, None, _ret("hit", 640, 340), _ret("hit", 640, 340)])
        res_nf, nf_moves = _run_aim(
            _aim_rt(lambda: f0, logs=nf_logs), lambda *_a, **_kw: next(nf_rings, None),
            t_center, tracker=cv_mod.CoastalAdaptiveTracker(), direct=False, unhide=True,
        )
        self.assertEqual(res_nf.status, "hit_cast")
        self.assertIn((0, -240), nf_moves)
        self.assertTrue(any("尝试上移落点显露（dy=-240）" in m for m in nf_logs))

        # 6. Mid-aim recovery tiers grouped by detection tick:
        #    (a) Downward closed-loop loss (unhide=True, gain_y=7.5): streak 2=-240 floor, streak 3=-375, streak 4=-562;
        #    (b) Duplicate None frames after streak-2 recovery wait without stacking streak 3, and frozen frames still exit;
        #    (c) Coastal (unhide=False) downward loss uses pure 50% pullback without -240 floor or upward escalation;
        #    (d) Upward boundary: dy==-161 pulls down twice (no streak-4 unhide); dy==-160 escalates upward on streaks 3-4.
        def _run_step_grouped(
            frames: list[np.ndarray],
            rings: list[cv_mod.CastReticle | None],
            target: cv_mod.FishShadow,
            *,
            tr: cv_mod.CoastalAdaptiveTracker,
            unhide: bool,
        ) -> tuple[cv_mod.AimResult, dict[int, tuple[int, int]], list[str]]:
            f_it, r_it = iter(frames), iter(rings)
            step = [-1]
            grouped: dict[int, tuple[int, int]] = {}
            logs_g: list[str] = []

            def _det(*_a, **_kw):
                step[0] += 1
                return next(r_it, None)

            def _mv(_c, dx: int, dy: int, **_kw) -> bool:
                px, py = grouped.get(step[0], (0, 0))
                grouped[step[0]] = (px + dx, py + dy)
                return True

            res_g, _ = _run_aim(
                _aim_rt(lambda: next(f_it, frames[-1]), logs=logs_g), _det,
                target, tracker=tr, unhide=unhide, move_fn=_mv,
            )
            return res_g, grouped, logs_g

        alt_frames = [f0, f0, f1, f0, f1, f0, f1, f0, f1, f0, f1, f0, f1]
        low_target = _fish(720, 560, dist=200)
        dn_rings = [
            _ret("miss", 520, 420), _ret("miss", 700, 480), _ret("miss", 700, 480),  # step 2: downward closed-loop
            None, None, None, None,  # steps 3..6 -> streaks 1..4
            _ret("hit", 720, 560), _ret("hit", 720, 560),
        ]
        res_dn, dn_steps, dn_logs = _run_step_grouped(alt_frames, dn_rings, low_target, tr=_tracker(4.7, 7.5), unhide=True)
        self.assertEqual(res_dn.status, "hit_cast")
        self.assertGreater(dn_steps[2][1], 0)
        self.assertEqual(dn_steps[4][1], -240)
        self.assertEqual(dn_steps[5][1], -375)
        self.assertEqual(dn_steps[6][1], -562)
        self.assertTrue(any("第 2 次, dy=-375" in m for m in dn_logs))
        self.assertTrue(any("第 3 次, dy=-562" in m for m in dn_logs))

        # (b) Two duplicate pre-recovery None frames after streak 2 do NOT stack streak 3 (-375).
        dup_frames = [f0, f0, f1, f0, f1, f0, f0, f0, f1, f0]
        dup_rings = [
            _ret("miss", 520, 420), _ret("miss", 700, 480), _ret("miss", 700, 480),
            None, None,  # step 4 (frame f0) fires streak 2 (-240)
            None, None,  # steps 5-6: duplicate f0 frames -> must wait without escalating!
            _ret("hit", 720, 560), _ret("hit", 720, 560),
        ]
        res_dup, dup_steps, dup_logs = _run_step_grouped(dup_frames, dup_rings, low_target, tr=_tracker(4.7, 7.5), unhide=True)
        self.assertEqual(res_dup.status, "hit_cast")
        self.assertEqual(dup_steps[4][1], -240)
        self.assertNotIn(5, dup_steps)
        self.assertNotIn(6, dup_steps)
        self.assertFalse(any("加大上移幅度" in m for m in dup_logs))

        # Permanently frozen None frames hit the bounded dup-wait cap and still exit cleanly via no_reticle.
        frozen_frames = [f0, f0, f1, f0, f1, f0] + [f0] * 16
        frozen_rings = [_ret("miss", 520, 420), _ret("miss", 700, 480), _ret("miss", 700, 480)] + [None] * 16
        with (
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled("no_reticle", False, None)),
            patch.object(cv_mod, "_settle_cancelled_release", return_value=cv_mod.AimResult("cancelled", f0, cancel_reason="no_reticle")),
        ):
            res_frz, _, _ = _run_step_grouped(frozen_frames, frozen_rings, low_target, tr=_tracker(4.7, 7.5), unhide=True)
        self.assertEqual((res_frz.status, res_frz.cancel_reason), ("cancelled", "no_reticle"))

        # (c) Coastal (unhide=False): small downward move (dy=+88 -> 50% pullback=-44) has NO -240 floor or upward escalation.
        coast_target = _fish(700, 500, dist=180)
        coast_rings = [
            _ret("miss", 520, 500), _ret("miss", 700, 460), _ret("miss", 700, 460),  # step 2: ey=+40, gain_y=4.0 -> dy=+88
            None, None, None, None,
            _ret("hit", 700, 500), _ret("hit", 700, 500),
        ]
        res_co, co_steps, co_logs = _run_step_grouped(alt_frames, coast_rings, coast_target, tr=_tracker(4.7, 4.0), unhide=False)
        self.assertEqual(res_co.status, "hit_cast")
        self.assertEqual(co_steps[2][1], 88)
        self.assertEqual(co_steps[4][1], -44)
        self.assertNotIn(5, co_steps)
        self.assertNotIn(6, co_steps)
        self.assertFalse(any("加大上移幅度" in m for m in co_logs))

        # (d) Exact strong-upward boundary: dy==-161 (< -160) pulls down twice (streaks 2 & 3, no streak 4);
        #     dy==-160 (NOT < -160) pulls down on streak 2 and escalates upward on streaks 3-4.
        bnd_target = _fish(700, 340, dist=180)
        bnd_rings = [
            _ret("miss", 520, 340), _ret("miss", 700, 398), _ret("miss", 700, 398),  # step 2: ey=-58, dist=58 (scale=0.55)
            None, None, None, None,
            _ret("hit", 700, 340), _ret("hit", 700, 340),
        ]
        res_161, st_161, logs_161 = _run_step_grouped(alt_frames, bnd_rings, bnd_target, tr=_tracker(4.7, 5.15), unhide=True)
        self.assertEqual(res_161.status, "hit_cast")
        self.assertEqual(st_161[2][1], -161)
        self.assertEqual(st_161[4][1], 80)
        self.assertEqual(st_161[5][1], 80)
        self.assertNotIn(6, st_161)
        self.assertFalse(any("加大上移幅度" in m for m in logs_161))

        res_160, st_160, logs_160 = _run_step_grouped(alt_frames, bnd_rings, bnd_target, tr=_tracker(4.7, 5.12), unhide=True)
        self.assertEqual(res_160.status, "hit_cast")
        self.assertEqual(st_160[2][1], -160)
        self.assertEqual(st_160[4][1], 80)
        self.assertEqual(st_160[5][1], -256)
        self.assertEqual(st_160[6][1], -384)
        self.assertTrue(any("加大上移幅度" in m for m in logs_160))

    def test_awaiting_response_forward_diagonal_travel_and_retry_near_threshold(self) -> None:
        servo = cv_mod._ReticleServo(_tracker(6.0, 6.0, samples=1), 1.0, flick=True)
        servo.send_single(object(), _ret("miss", 500, 350), 600, 0, move_fn=lambda *_a, **_kw: True)  # expected (+100, 0)
        # Diagonal boundary slide accepted; jitter / perpendicular / backward / still rejected.
        self.assertFalse(servo.awaiting_response(_ret("miss", 505, 358), near=False))
        for bad in (_ret("miss", 502, 358), _ret("miss", 501, 362), _ret("miss", 488, 350), _ret("miss", 503, 352)):
            self.assertTrue(servo.awaiting_response(bad, near=False))
        # Near mode accepts actual>=6.0 with progress>=max(2.5, 0.35*actual).
        self.assertFalse(servo.awaiting_response(_ret("miss", 503, 356), near=True))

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
        self.assertGreater(cold.accept(1, 7.5, g, confirmed_large=False), 6.4)

        # 2. Disk-seeded steady-state GainHistory ignores a single outlier and widens on 2 consecutive shifts.
        seeded = GainHistory((6.0, 7.5))
        for _ in range(3):
            seeded.accept(1, 7.5, 7.5, confirmed_large=False)
        self.assertAlmostEqual(seeded.accept(1, 4.5, 7.5, confirmed_large=True), 7.5, places=4)
        self.assertLess(seeded.accept(1, 4.5, 7.5, confirmed_large=True), 6.9)

        # 3. Cold-start regular closed-loop updates X at 0.45 weight; X overshoot blocks upward push.
        rt = SimpleNamespace(stopped=False, frame_viewport=None, log=lambda *_a, **_kw: None)
        tr = _tracker(4.0, 3.5)
        tr.begin_flick(rt, "pond")  # type: ignore[arg-type]
        servo = cv_mod._ReticleServo(tr, 1.0, flick=True)
        r0 = _ret("miss", 500, 400)
        servo.send_single(object(), r0, 380, 0, move_fn=lambda *_a, **_kw: True)
        r1 = _ret("miss", 600, 400)  # obs=3.8 -> 0.8*4.0 + 0.2*3.8 = 3.96
        servo.calibrate(r1, direct=True)
        assert tr._flick_trial is not None
        self.assertAlmostEqual(tr._flick_trial.values[0] or 0.0, 3.96, places=4)
        servo.send_single(object(), r1, 144, 0, move_fn=lambda *_a, **_kw: True)
        servo.calibrate(_ret("miss", 630, 400), direct=False)  # obs=4.8 -> 0.55*3.96 + 0.45*4.8 = 4.338
        self.assertAlmostEqual(tr._flick_trial.values[0] or 0.0, 4.338, places=4)

        tr_os = _tracker(6.0, 3.5, samples=1)
        tr_os.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_os._flick_trial is not None
        tr_os._flick_trial.overshot_axes[0] = True
        servo_os = cv_mod._ReticleServo(tr_os, 1.0, flick=True)
        servo_os.send_single(object(), r0, 210, 0, move_fn=lambda *_a, **_kw: True)
        servo_os.calibrate(_ret("miss", 530, 400), direct=False)  # obs=7.0 > 6.0
        self.assertIsNone(tr_os._flick_trial.values[0])

        # 4. Partial commit on 多次纠偏 (<=6 corrections): commits confirmed_large Y axis only,
        #    and protects confirmed_large snapshot from later regular closed-loop overwrite.
        tr2 = _tracker(4.0, 3.3, samples=1)
        tr2.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr2._flick_trial is not None
        servo2 = cv_mod._ReticleServo(tr2, 1.0, flick=True)
        for step_i in range(4):
            tr2._flick_trial.motion(direct=False, probing=False, retry=False)
            if step_i < 2:
                servo2.send_single(object(), _ret("miss", 500, 400), 0, 105, move_fn=lambda *_a, **_kw: True)
                servo2.calibrate(_ret("miss", 500, 415), direct=False)
        self.assertEqual(tr2._flick_trial.rejected, "多次纠偏")
        self.assertEqual(tuple(tr2._flick_trial.confirmed_large), (False, True))
        tr2.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        assert tr2.reticle_gain is not None
        self.assertGreater(tr2.reticle_gain[1], 3.3 * 1.2)
        self.assertAlmostEqual(tr2.reticle_gain[0], 4.0, places=4)

        tr_snap = cv_mod.CoastalAdaptiveTracker()
        tr_snap.begin_flick(rt, "pond")  # type: ignore[arg-type]
        tr_snap.record_reticle_gain(4.0, 3.3, observed=(True, True))
        tr_snap.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        tr_snap.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_snap._flick_trial is not None
        tr_snap.record_reticle_gain(4.0, 6.0, observed=(False, True), confirmed_large=(False, True))
        tr_snap.record_reticle_gain(4.0, 3.8, observed=(False, True), confirmed_large=(False, False))
        self.assertEqual((tr_snap._flick_trial.values[1], tr_snap._flick_trial.confirmed_large_values[1]), (6.0, 6.0))
        for _ in range(4):
            tr_snap._flick_trial.motion(direct=False, probing=False, retry=False)
        tr_snap.finish_flick(rt, cv_mod.AimResult("hit_cast", np.zeros((1, 1, 3), dtype=np.uint8)))  # type: ignore[arg-type]
        assert tr_snap.reticle_gain is not None
        self.assertAlmostEqual(tr_snap.reticle_gain[1], round(3.3 * 1.35, 4), places=4)

        # 5. X-only consecutive overshoots must NOT clear Y cross-cast _correction_gain candidates.
        tr3 = cv_mod.CoastalAdaptiveTracker()
        tr3.confirm_correction_gain(1, 7.4)
        tr3.record_flick_result(overshot=True, axes=(True, False))
        tr3.record_flick_result(overshot=True, axes=(True, False))
        self.assertFalse(tr3.allow_flick())
        self.assertEqual(tr3._correction_gain.get(1), [7.4])

    def test_established_axis_blocks_partial_large_and_upward_closed_loop_after_direct(self) -> None:
        from maapetit.agent.flick_calibration import GainHistory

        rt = SimpleNamespace(stopped=False, frame_viewport=None, log=lambda *_a, **_kw: None)
        empty = np.zeros((1, 1, 3), dtype=np.uint8)

        # 1. Established X axis skips allow_partial_large on 5-correction cast while unestablished Y still commits.
        tr_mixed = _tracker(4.6, 3.2, samples=1)
        tr_mixed._gain_history = GainHistory((4.6, None))
        tr_mixed.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_mixed._flick_trial is not None
        tr_mixed.confirm_correction_gain(0, 6.9)
        tr_mixed.record_reticle_gain(6.9, 6.8, observed=(True, True), confirmed_large=(True, True))
        for _ in range(5):
            tr_mixed._flick_trial.motion(direct=False, probing=False, retry=False)
        tr_mixed.finish_flick(rt, cv_mod.AimResult("hit_cast", empty))  # type: ignore[arg-type]
        assert tr_mixed.reticle_gain is not None
        self.assertAlmostEqual(tr_mixed.reticle_gain[0], 4.6, places=4)
        self.assertGreater(tr_mixed.reticle_gain[1], 3.2 * 1.2)
        self.assertNotIn(0, tr_mixed._correction_gain)

        # 2. Both axes established -> 5-correction cast with confirmed_large is skipped completely.
        tr_both = _tracker(4.6, 7.5, samples=1)
        tr_both._gain_history = GainHistory((4.6, 7.5))
        tr_both.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_both._flick_trial is not None
        tr_both.record_reticle_gain(6.8, 7.5, observed=(True, False), confirmed_large=(True, False))
        for _ in range(5):
            tr_both._flick_trial.motion(direct=False, probing=False, retry=False)
        tr_both.finish_flick(rt, cv_mod.AimResult("hit_cast", empty))  # type: ignore[arg-type]
        assert tr_both.reticle_gain is not None
        self.assertAlmostEqual(tr_both.reticle_gain[0], 4.6, places=4)

        # 3. Established axis uses 0.25 weight; clean direct blocks upward closed-loop (regular & large),
        #    while downward closed-loop correction still applies at 0.25 weight.
        tr_steady = _tracker(4.6, 7.5)
        tr_steady._gain_history = GainHistory((4.6, 7.5))
        tr_steady.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_steady._flick_trial is not None
        servo = cv_mod._ReticleServo(tr_steady, 1.0, flick=True)
        r0 = _ret("miss", 500, 400)
        servo.send_single(object(), r0, 440, 0, move_fn=lambda *_a, **_kw: True)
        r1 = _ret("miss", 600, 400)  # obs=4.4 -> 0.75*4.6 + 0.25*4.4 = 4.55
        servo.calibrate(r1, direct=True)
        self.assertTrue(tr_steady._flick_trial.direct_observed[0])
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        servo.send_single(object(), r1, 162, 0, move_fn=lambda *_a, **_kw: True)
        r2 = _ret("miss", 630, 400)  # obs=5.4 > 4.55 -> blocked
        servo.calibrate(r2, direct=False)
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        servo.send_single(object(), r2, 150, 0, move_fn=lambda *_a, **_kw: True)
        r3 = _ret("miss", 650, 400)  # obs=7.5 > 4.55 -> blocked without polluting candidates
        servo.calibrate(r3, direct=False)
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.55, places=4)
        self.assertNotIn(0, tr_steady._correction_gain)
        servo.send_single(object(), r3, 166, 0, move_fn=lambda *_a, **_kw: True)
        servo.calibrate(_ret("miss", 690, 400), direct=False)  # obs=4.15 -> 0.75*4.55 + 0.25*4.15 = 4.45
        self.assertAlmostEqual(tr_steady._flick_trial.values[0] or 0.0, 4.45, places=4)

        # 4. Real sensitivity jump (4.6 -> 8.0) leaves direct_observed[0]=False; 2 consecutive casts relocate
        #    stable gain upward within +-20% cap.
        tr_dpi = _tracker(4.6, 7.5)
        tr_dpi._gain_history = GainHistory((4.6, 7.5))
        tr_dpi._gain_history.accept(0, 4.6, 4.6)
        tr_dpi._gain_history.accept(0, 4.6, 4.6)
        for cast_idx in range(2):
            tr_dpi.begin_flick(rt, "pond")  # type: ignore[arg-type]
            assert tr_dpi._flick_trial is not None
            servo_dpi = cv_mod._ReticleServo(tr_dpi, 1.0, flick=True)
            servo_dpi.send_single(object(), r0, 480, 0, move_fn=lambda *_a, **_kw: True)
            r_dpi1 = _ret("miss", 560, 400)  # obs=8.0 (outside 4.6*1.35)
            servo_dpi.calibrate(r_dpi1, direct=True)
            self.assertFalse(tr_dpi._flick_trial.direct_observed[0])
            servo_dpi.send_single(object(), r_dpi1, 240, 0, move_fn=lambda *_a, **_kw: True)
            servo_dpi.calibrate(_ret("miss", 590, 400), direct=False)
            self.assertTrue(tr_dpi._flick_trial.confirmed_large[0])
            self.assertGreater(tr_dpi._flick_trial.values[0] or 0.0, 7.0)
            tr_dpi.finish_flick(rt, cv_mod.AimResult("hit_cast", empty))  # type: ignore[arg-type]
            assert tr_dpi.reticle_gain is not None
            if cast_idx == 0:
                self.assertAlmostEqual(tr_dpi.reticle_gain[0], 4.6, places=4)
            else:
                self.assertGreater(tr_dpi.reticle_gain[0], 5.2)
                self.assertLessEqual(tr_dpi.reticle_gain[0], round(4.6 * 1.20, 4))

        # 5. Established axis breaks upward tolerance ratchet: inflated gain 6.2 accepts clean direct overshoot
        #    obs=4.5 (0.726g >= 0.65g) to learn downward, while rejecting damped obs=8.0 (1.29g > 1.25g).
        tr_inf = _tracker(6.2, 7.5)
        tr_inf._gain_history = GainHistory((6.2, 7.5))
        tr_inf.begin_flick(rt, "pond")  # type: ignore[arg-type]
        assert tr_inf._flick_trial is not None
        servo_inf = cv_mod._ReticleServo(tr_inf, 1.0, flick=True)
        servo_inf.send_single(object(), r0, 400, 0, move_fn=lambda *_a, **_kw: True)
        servo_inf.calibrate(_ret("miss", 550, 400), direct=True)  # obs=8.0 (1.29*6.2 > 1.25g) -> rejected!
        self.assertIsNone(tr_inf._flick_trial.values[0])
        servo_inf.clear_history()
        servo_inf.send_single(object(), r0, 450, 0, move_fn=lambda *_a, **_kw: True)
        servo_inf.calibrate(_ret("miss", 600, 400), direct=True)  # obs=4.5 (0.726*6.2 >= 0.65g) -> accepted downward!
        self.assertAlmostEqual(tr_inf._flick_trial.values[0] or 0.0, 0.75 * 6.2 + 0.25 * 4.5, places=4)

        # 6. Mid-aim target relocation in _confirm_verified_hit rejects trial so retargeted moves cannot poison gain.
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish_orig = _fish(640, 340)
        fish_reloc = _fish(780, 340)
        tr_reloc = _tracker(3.2, 7.5, samples=1)
        rt_reloc = _aim_rt(lambda: f0)
        tr_reloc.begin_flick(rt_reloc, "pond")  # type: ignore[arg-type]
        reloc_rings = iter([
            _ret("hit", 640, 340),  # initial hit
            _ret("miss", 640, 340),  # recheck slipped -> relocated to fish_reloc -> sets trial.rejected!
            _ret("hit", 780, 340),  # hit on fish_reloc
            _ret("hit", 780, 340),  # confirmed cast
        ])
        reloc_scans = iter([[fish_reloc], [fish_reloc], [fish_reloc]])
        res_reloc, _ = _run_aim(
            rt_reloc, lambda *_a, **_kw: next(reloc_rings, None), fish_orig,
            tracker=tr_reloc, fish_detector=lambda _f: next(reloc_scans, [fish_reloc]),
        )
        self.assertEqual(res_reloc.status, "hit_cast")
        assert tr_reloc._flick_trial is not None
        self.assertEqual(tr_reloc._flick_trial.rejected, "目标重定位")

        # Stationary brief "hit" -> "miss" flicker on the SAME fish (<= 40px) must NOT reject the trial.
        tr_same = _tracker(3.2, 7.5, samples=1)
        rt_same = _aim_rt(lambda: f0)
        tr_same.begin_flick(rt_same, "pond")  # type: ignore[arg-type]
        same_rings = iter([
            _ret("hit", 604, 340),   # initial hit (36px from fish_orig: no center nudge, outside 34px micro-probe)
            _ret("miss", 604, 340),  # brief recheck flicker while fish_orig stays stationary at (640, 340)
            _ret("hit", 638, 340),   # lock recovers via normal closed-loop step
            _ret("hit", 638, 340),   # confirmed cast
        ])
        res_same, _ = _run_aim(
            rt_same, lambda *_a, **_kw: next(same_rings, None), fish_orig,
            tracker=tr_same, fish_detector=lambda _f: [fish_orig],
        )
        self.assertEqual(res_same.status, "hit_cast")
        assert tr_same._flick_trial is not None
        self.assertEqual(tr_same._flick_trial.rejected, "")

    def test_center_nudge_does_not_calibrate_or_count_as_trial_correction(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = _tracker(5.0, 5.0)
        rt = _aim_rt(lambda: frame, viewport=SimpleNamespace(content_size=(1280, 720)))
        tracker.begin_flick(rt, "pond")  # type: ignore[arg-type]
        rings = iter([_ret("hit", 610, 340), _ret("hit", 610, 340), _ret("hit", 625, 340), _ret("hit", 625, 340)])
        res, _ = _run_aim(rt, lambda *_a, **_kw: next(rings, None), _fish(650, 340), tracker=tracker)
        self.assertEqual(res.status, "hit_cast")
        assert tracker._flick_trial is not None
        self.assertEqual(tracker._flick_trial.corrections, 0)
        self.assertIsNone(tracker._flick_trial.values[0])

    def test_stalled_red_exits_immediately_and_slipped_nudge_does_not_reuse_later_hit_frame(self) -> None:
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 20, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
        f3 = np.full((720, 1280, 3), 60, dtype=np.uint8)

        # 1. Stalled red reticle with small expected travel (~15.5px -> awaiting_response=True, is_clamped=False)
        #    exits immediately with timeout (no bounded retry) and fast-releases on fresh red.
        t_val, frame_idx, ring_idx, logs = [0.0], [0], [0], []

        def _fresh_frame() -> np.ndarray:
            frame_idx[0] += 1
            return np.full((720, 1280, 3), min(250, frame_idx[0] * 5), dtype=np.uint8)

        def _stalled_red(*_a, **_kw) -> cv_mod.CastReticle:
            ring_idx[0] += 1
            return _ret("miss", 520, 340) if ring_idx[0] == 1 else _ret("red", 680, 340)

        with patch("maapetit.agent.task_control.task_time") as tt:
            tt.monotonic.side_effect = lambda: t_val[0]
            res, _ = _run_aim(
                _aim_rt(_fresh_frame, logs=logs, sleep=lambda s: t_val.__setitem__(0, t_val[0] + max(0.05, s))),
                _stalled_red, _fish(708, 340), tracker=_tracker(4.0, 4.0),
            )
        self.assertEqual((res.status, res.cancel_reason), ("cancelled", "timeout"))
        self.assertTrue(any("落点未响应移动，取消本次瞄准（timeout）" in m for m in logs))
        self.assertFalse(any("纠偏响应不足" in m for m in logs))
        self.assertTrue(any("落点已在不可抛红区，直接松手取消" in m for m in logs))

        # 2. If post-nudge frame slips to "miss", just_center_nudged is cleared so a subsequent
        #    closed-loop "hit" still performs a fresh capture inside _confirm_verified_hit.
        cap_count = [0]
        frames2 = iter([f0, f0, f0, f1, f2, f3])
        rings2 = iter([
            _ret("hit", 610, 340), _ret("hit", 610, 340), _ret("miss", 625, 340),
            _ret("hit", 648, 340), _ret("hit", 648, 340),
        ])
        res2, _ = _run_aim(
            _aim_rt(lambda: (cap_count.__setitem__(0, cap_count[0] + 1), next(frames2, f3))[1]),
            lambda *_a, **_kw: next(rings2, None), _fish(650, 340), tracker=_tracker(5.0, 5.0),
        )
        self.assertEqual((res2.status, cap_count[0]), ("hit_cast", 6))


if __name__ == "__main__":
    unittest.main()
