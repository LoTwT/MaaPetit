from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from maapetit.agent import coastal_vision as cv
from maapetit.agent.flick_calibration import FlickCalibration
from maapetit.agent.game_view import GameViewport


class FlickCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        local = patch('maapetit.agent.flick_calibration.app_root', return_value=self.root)
        local.start()
        self.addCleanup(local.stop)
        self.rt = SimpleNamespace(frame_viewport=GameViewport((1920, 1200), 0, 1200), log=Mock(), stopped=False)
        self.hit = cv.AimResult('hit_cast', None)

    def test_resume_after_restart_and_keep_learning_per_axis(self):
        tracker = cv.CoastalAdaptiveTracker()
        tracker.begin_flick(self.rt, 'coastal')
        tracker.record_reticle_gain(6.5, 3.2, observed=(True, False))
        tracker.finish_flick(self.rt, self.hit)
        fresh = cv.CoastalAdaptiveTracker()
        fresh.begin_flick(self.rt, 'coastal')
        self.assertEqual(fresh.reticle_gain, (6.5, 3.2))
        self.assertEqual(fresh.direct_confidence(200, 0), 1)
        self.assertEqual(fresh.direct_confidence(0, 200), 0)
        fresh.record_reticle_gain(6.5, 5.4, observed=(False, True))
        fresh.finish_flick(self.rt, self.hit)
        another = cv.CoastalAdaptiveTracker()
        another.begin_flick(self.rt, 'coastal')
        servo = cv._ReticleServo(another, self.rt.frame_viewport.vertical_scale, flick=True)
        self.assertAlmostEqual(servo.gain_y, 6.0)
        self.assertEqual(servo.gain_x, 6.5)
        another.begin_flick(self.rt, 'pond')
        self.assertIsNone(another.reticle_gain)
        self.rt.frame_viewport = GameViewport((1920, 1080), 0, 1080)
        another.begin_flick(self.rt, 'coastal')
        self.assertIsNone(another.reticle_gain)

    def test_cancellation_and_unobserved_axes_cannot_replace_saved_values(self):
        tracker = cv.CoastalAdaptiveTracker()
        for status, gain, observed in [('hit_cast', (5, 6), (True, True)),
                                       ('cancelled', (9, 9), (True, True)),
                                       ('hit_cast', (9, 7), (False, True))]:
            tracker.begin_flick(self.rt, 'pond')
            tracker.record_reticle_gain(*gain, observed=observed)
            tracker.finish_flick(self.rt, cv.AimResult(status, None))
        self.assertEqual(FlickCalibration(('pond', 1920, 1200)).load(), (5, 6.25))
        self.assertEqual(tracker.reticle_gain, (5, 6.25))
        tracker.begin_flick(self.rt, 'pond')
        tracker.record_reticle_gain(8, 8)
        self.rt.stopped = True
        tracker.finish_flick(self.rt, self.hit)
        self.assertEqual(FlickCalibration(('pond', 1920, 1200)).load(), (5, 6.25))

    def test_failed_cast_does_not_promote_temporary_gain_or_candidate(self):
        tracker = cv.CoastalAdaptiveTracker()
        tracker.begin_flick(self.rt, 'coastal')
        tracker.record_reticle_gain(6.58, 4.24)
        tracker.finish_flick(self.rt, self.hit)
        for reason in ('timeout', 'out_of_range', 'on_target_miss'):
            tracker.begin_flick(self.rt, 'coastal')
            for x in (6.15, 6.66, 7.32, 8.03):
                tracker.record_reticle_gain(x, 4.24, observed=(True, False))
            self.assertIsNone(tracker.confirm_correction_gain(0, 9.0))
            tracker.finish_flick(self.rt, cv.AimResult('cancelled', None, cancel_reason=reason))
            self.assertEqual(cv._ReticleServo(tracker, 1.0, flick=True).gain_x, 6.58)
            self.assertEqual(tracker.direct_confidence(100, 0), 1)
        self.assertEqual(FlickCalibration(('coastal', 1920, 1200)).load(), (6.58, 4.24))

    def test_noisy_hits_do_not_update_stable_gain(self):
        tracker = cv.CoastalAdaptiveTracker()
        for case in ('retry', 'probe', 'long'):
            tracker.begin_flick(self.rt, 'pond')
            trial = tracker._flick_trial
            assert trial is not None
            for _ in range(4 if case == 'long' else 1):
                trial.motion(direct=False, probing=case == 'probe', retry=case == 'retry')
            tracker.record_reticle_gain(9.13, 4.69)
            tracker.finish_flick(self.rt, self.hit)
            self.assertIsNone(tracker.reticle_gain)
        self.assertFalse(self.root.joinpath('config').exists())

    def test_overshoot_fallback_soft_downgrades_and_learns_clean_recovery(self):
        tracker = cv.CoastalAdaptiveTracker()
        for _ in range(2):
            tracker.begin_flick(self.rt, 'pond')
            tracker.record_reticle_gain(8.0, 8.0)
            tracker.finish_flick(self.rt, self.hit)
        self.assertEqual(tracker.direct_confidence(200, 200), 2)

        tracker.begin_flick(self.rt, 'pond')
        trial = tracker._flick_trial
        assert trial is not None
        tracker.record_flick_result(overshot=True)
        tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        # Confidence steps down from 2 -> 1 instead of wiping all learned evidence.
        self.assertEqual(tracker.direct_confidence(200, 200), 1)
        self.assertEqual(tracker.reticle_gain, (8.0, 8.0))
        # A clean segmented recovery cast (up to 6 steps) can correct the overly high gain.
        for _ in range(5):
            trial.motion(direct=False, probing=False, retry=False)
        tracker.record_reticle_gain(6.0, 6.0)
        tracker.finish_flick(self.rt, self.hit)
        assert tracker.reticle_gain is not None
        self.assertLess(tracker.reticle_gain[0], 8.0)
        self.assertLess(tracker.reticle_gain[1], 8.0)
        self.assertEqual(FlickCalibration(('pond', 1920, 1200)).load(), tracker.reticle_gain)

    def test_overshoot_recovery_does_not_seed_unobserved_axis_into_history(self):
        # Single-axis calibrated cache: X=8.0 calibrated, Y unobserved (None -> runtime default 3.2).
        FlickCalibration(('pond', 1920, 1200)).save((8.0, 3.2), (True, False))
        tracker = cv.CoastalAdaptiveTracker()
        tracker.begin_flick(self.rt, 'pond')
        self.assertEqual(tracker.direct_confidence(200, 0), 1)
        self.assertEqual(tracker.direct_confidence(0, 200), 0)

        tracker.record_flick_result(overshot=True)
        tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        # First real Y observation on the recovery cast must not be dampened by a fake 3.2 seed.
        tracker.record_reticle_gain(8.0, 20.0, observed=(False, True))
        tracker.finish_flick(self.rt, self.hit)
        self.assertEqual(tracker.reticle_gain, (8.0, 20.0))
        self.assertEqual(FlickCalibration(('pond', 1920, 1200)).load(), (8.0, 20.0))

    def test_independent_aim_session_overshoot_keeps_reject_behavior(self):
        saved_calls: list[tuple[tuple[float, float], tuple[bool, bool]]] = []

        class _StubIndependentCache:
            key = ('pond', 1920, 1200)

            def save(self, values: tuple[float, float], observed: tuple[bool, bool]) -> bool:
                saved_calls.append((values, observed))
                return True

        tracker = cv.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(8.0, 8.0)
        tracker.record_reticle_gain(8.0, 8.0)
        tracker.start_aim_session(_StubIndependentCache())
        tracker.record_flick_result(overshot=True)
        tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        self.assertEqual(tracker.direct_confidence(200, 200), 0)
        tracker.record_reticle_gain(6.0, 6.0)
        tracker.finish_flick(self.rt, self.hit)
        self.assertEqual(saved_calls, [])
        self.assertEqual(tracker.reticle_gain, (8.0, 8.0))

    def test_outlier_bounded_and_median_keeps_stable_gain(self):
        tracker = cv.CoastalAdaptiveTracker()
        for x in (5.4, 5.4, 5.4, 9.9):
            tracker.begin_flick(self.rt, 'coastal')
            tracker.record_reticle_gain(x, 4.2)
            tracker.finish_flick(self.rt, self.hit)
        self.assertEqual(tracker.reticle_gain, (5.4, 4.2))
        fresh = cv.CoastalAdaptiveTracker()
        fresh.begin_flick(self.rt, 'coastal')
        fresh.record_reticle_gain(10, 4.2)
        fresh.finish_flick(self.rt, self.hit)
        self.assertEqual(fresh.reticle_gain, (5.832, 4.2))

    def test_invalid_cache_and_failed_replace_are_nonfatal(self):
        store = FlickCalibration(('pond', 1920, 1200))
        store.path.parent.mkdir(parents=True)
        for data in ('{', '[]', '{"version":2,"x":true,"y":5}', '{"version":2,"x":NaN,"y":1}',
                     '{"version":2,"x":41,"y":2}', '{"version":1,"x":8,"y":2}'):
            store.path.write_text(data, encoding='utf8')
            self.assertIsNone(store.load())
        self.assertTrue(store.save((24.5, 35.0), (True, True)))
        self.assertEqual(store.load(), (24.5, 35.0))
        self.assertTrue(store.save((5, 6), (True, True)))
        with patch('maapetit.agent.flick_calibration.os.replace', side_effect=PermissionError):
            self.assertFalse(store.save((9, 9), (True, True)))
        self.assertEqual(store.load(), (5, 6))
        self.assertEqual(list(store.path.parent.iterdir()), [store.path])
