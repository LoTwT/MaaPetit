from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from maapetit.agent import fishing_shared as fs
from maapetit.agent.action import bazaar_bridge_fishing as bf_mod
from maapetit.agent.action import coastal_fishing as cf_mod
from maapetit.agent.action import fishing as f_mod
from maapetit.agent.fishing_vision import NO_STAMINA_KEYWORDS


class _FakeRuntime:
    def __init__(self, frames=None, *, texts=None, stop_after: int | None = None):
        self._frames = list(frames or ["f0"])
        self._idx = 0
        self._texts = dict(texts or {})
        self._stop_after = stop_after
        self.stopped = False
        self.logs: list[str] = []
        self.sleeps: list[float] = []
        self.controller = object()

    def capture(self):
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
        else:
            frame = self._frames[-1]
        if self._stop_after is not None and self._idx >= self._stop_after:
            self.stopped = True
        return frame

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)

    def log(self, msg: str, **_kw) -> None:
        self.logs.append(msg)

    def find_text(self, keywords, *, roi=None, frame=None, ignore_case=True):
        matched = self._texts.get(frame)
        if matched is None:
            return None
        for kw in keywords:
            if kw in matched:
                return SimpleNamespace(text=matched)
        return None


class _FakeAdapter:
    def __init__(self):
        self.checked = 0
        self.released = 0

    def check(self) -> None:
        self.checked += 1

    def release(self) -> None:
        self.released += 1


class _FakeFoodVision:
    def __init__(self, *, ready: bool = True, hud_visible: bool = True, hunger_zero: bool = True, food_configured: bool = True):
        self.ready = ready
        self._state = SimpleNamespace(
            hud_visible=hud_visible,
            hunger_zero=hunger_zero,
            food_configured=food_configured,
        )

    def inspect(self, _frame):
        return self._state


class _FakeClock:
    def __init__(self, step: float = 0.2):
        self.t = 0.0
        self.step = step

    def monotonic(self) -> float:
        cur = self.t
        self.t += self.step
        return cur


class FishingSharedTests(unittest.TestCase):
    def test_hooks_from_namespace_overrides_matching_entries(self) -> None:
        sentinel = lambda *_a, **_kw: "custom"
        hooks = fs.FishingRuntimeHooks.from_namespace({"run_reel_loop": sentinel, "unrelated": 123})
        self.assertIs(hooks.run_reel_loop, sentinel)
        self.assertIs(hooks.perform_safe_eat, fs.DEFAULT_HOOKS.perform_safe_eat)

    def test_is_zero_hunger_checks_ready_and_hud(self) -> None:
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(ready=False), "f"))
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(hud_visible=False, hunger_zero=True), "f"))
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(hud_visible=True, hunger_zero=False), "f"))
        self.assertTrue(fs.is_zero_hunger(_FakeFoodVision(hud_visible=True, hunger_zero=True), "f"))

    def test_record_catch_info_updates_counter(self) -> None:
        counts: Counter[str] = Counter()
        hooks = fs.FishingRuntimeHooks(
            recognize_catch_info=lambda *_a, **_kw: SimpleNamespace(name="星光鱼", is_radiant=True),
        )
        info = fs.record_catch_info(_FakeRuntime(), counts, hooks=hooks)
        self.assertEqual(info.name, "星光鱼")
        self.assertTrue(info.is_radiant)
        self.assertEqual(counts["星光鱼"], 1)

        empty_hooks = fs.FishingRuntimeHooks(
            recognize_catch_info=lambda *_a, **_kw: SimpleNamespace(name=None, is_radiant=False),
        )
        empty_info = fs.record_catch_info(_FakeRuntime(), counts, hooks=empty_hooks)
        self.assertIsNone(empty_info.name)
        self.assertEqual(dict(counts), {"星光鱼": 1})

    def test_pitch_to_top_down_moves_camera_and_respects_stop(self) -> None:
        rt = _FakeRuntime()
        ad = _FakeAdapter()
        moves: list[tuple[int, int]] = []
        hooks = fs.FishingRuntimeHooks(relative_camera=lambda _c, dx, dy: moves.append((dx, dy)))
        fs.pitch_to_top_down(rt, ad, steps=3, dy_step=200, settle_s=0.1, hooks=hooks)
        self.assertEqual(ad.checked, 1)
        self.assertEqual(moves, [(0, 200), (0, 200), (0, 200)])
        self.assertEqual(rt.sleeps, [0.03, 0.03, 0.03, 0.1])

        rt2 = _FakeRuntime()
        moves2: list[tuple[int, int]] = []

        def _stop_on_second(_c, dx, dy):
            moves2.append((dx, dy))
            if len(moves2) == 2:
                rt2.stopped = True

        fs.pitch_to_top_down(
            rt2,
            _FakeAdapter(),
            steps=5,
            dy_step=180,
            settle_s=0.12,
            hooks=fs.FishingRuntimeHooks(relative_camera=_stop_on_second),
        )
        self.assertEqual(len(moves2), 2)

    def test_ensure_stamina_branches(self) -> None:
        stub_vision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        rt = _FakeRuntime()
        ad = _FakeAdapter()
        ok, eats, frame, released = fs.ensure_stamina(
            rt, ad, _FakeFoodVision(hunger_zero=False), "f0", auto_eat=True, mode_label="海岸巡逻钓鱼",
            fishing_vision=stub_vision,
        )
        self.assertEqual((ok, eats, frame, released), (True, 0, "f0", False))
        self.assertEqual(ad.released, 0)

        rt_no_auto = _FakeRuntime()
        ad_no_auto = _FakeAdapter()
        ok, eats, _, released = fs.ensure_stamina(
            rt_no_auto, ad_no_auto, _FakeFoodVision(hunger_zero=True), "f0", auto_eat=False, mode_label="街市绕桥钓鱼",
            fishing_vision=stub_vision,
        )
        self.assertEqual((ok, eats, released), (False, 0, True))
        self.assertEqual(ad_no_auto.released, 1)
        self.assertTrue(any("街市绕桥钓鱼" in m for m in rt_no_auto.logs))

        rt_no_cfg = _FakeRuntime()
        ok, _, _, released = fs.ensure_stamina(
            rt_no_cfg, _FakeAdapter(), _FakeFoodVision(food_configured=False), "f0", auto_eat=True, mode_label="海岸巡逻钓鱼",
            fishing_vision=stub_vision,
        )
        self.assertEqual((ok, released), (False, True))
        self.assertTrue(any("未配置食物" in m for m in rt_no_cfg.logs))

        rt_eat = _FakeRuntime()
        hooks_ok = fs.FishingRuntimeHooks(perform_safe_eat=lambda *_a, **_kw: (True, 1, "f_after"))
        ok, eats, latest, released = fs.ensure_stamina(
            rt_eat, _FakeAdapter(), _FakeFoodVision(), "f0", auto_eat=True, mode_label="海岸巡逻钓鱼",
            fishing_vision=stub_vision, hooks=hooks_ok,
        )
        self.assertEqual((ok, eats, latest, released), (True, 1, "f_after", True))

        rt_fail = _FakeRuntime()
        hooks_fail = fs.FishingRuntimeHooks(perform_safe_eat=lambda *_a, **_kw: (False, 0, "f_fail"))
        ok, eats, latest, released = fs.ensure_stamina(
            rt_fail, _FakeAdapter(), _FakeFoodVision(), "f0", auto_eat=True, mode_label="海岸巡逻钓鱼",
            fishing_vision=stub_vision, hooks=hooks_fail,
        )
        self.assertEqual((ok, eats, latest, released), (False, 0, "f_fail", True))
        self.assertTrue(any("连续 2 次按 Z" in m for m in rt_fail.logs))

    def test_try_fallback_eat_order_and_unconfirmed_policy(self) -> None:
        events: list[str] = []

        def _retract(_rt, _ad, _fv, ref, **_kw):
            events.append("retract")
            return ref

        def _eat(*_a, **_kw):
            events.append("eat")
            return (False, 0, None)

        stub_vision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        hooks = fs.FishingRuntimeHooks(retract_if_line_still_active=_retract, perform_safe_eat=_eat)
        rt_strict = _FakeRuntime()
        ad = _FakeAdapter()
        res_strict = fs.try_fallback_eat(
            rt_strict, _FakeFoodVision(), "f0",
            auto_eat=True, exhausted_recoveries=0, reason="low", mode_label="海岸巡逻钓鱼",
            continue_on_unconfirmed=False, fishing_vision=stub_vision, adapter=ad, hooks=hooks,
        )
        self.assertEqual(events, ["retract", "eat"])
        self.assertEqual(ad.released, 1)
        self.assertFalse(res_strict.should_continue)
        self.assertEqual(res_strict.next_recoveries, 1)
        self.assertTrue(any("未能确认体力恢复" in m for m in rt_strict.logs))

        rt_spot = _FakeRuntime()
        res_spot = fs.try_fallback_eat(
            rt_spot, _FakeFoodVision(), "f0",
            auto_eat=True, exhausted_recoveries=0, reason="low", mode_label="自动钓鱼",
            continue_on_unconfirmed=True, fishing_vision=stub_vision, hooks=hooks,
        )
        self.assertTrue(res_spot.should_continue)
        self.assertFalse(res_spot.recovered)
        self.assertEqual(res_spot.next_recoveries, 1)
        self.assertEqual(rt_spot.logs, [])

    def test_confirm_cast_entered_statuses(self) -> None:
        vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda f: f == "tab_on")
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            ok = fs.confirm_cast_entered(_FakeRuntime(["tab_on", "tab_off"]), vision)
            self.assertEqual(ok.status, "confirmed")
            self.assertEqual(ok.frame, "tab_off")

        stamina_kw = NO_STAMINA_KEYWORDS[0]
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            stam = fs.confirm_cast_entered(
                _FakeRuntime(["tab_on", "tab_off"], texts={"tab_off": stamina_kw}), vision,
            )
            self.assertEqual(stam.status, "stamina")
            self.assertEqual(stam.frame, "tab_off")

        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(1.2).monotonic):
            unconf = fs.confirm_cast_entered(
                _FakeRuntime(["tab_on", "tab_on", "tab_on"]), vision,
            )
            self.assertEqual(unconf.status, "unconfirmed")

    def test_confirm_cast_entered_short_circuits_when_tool_tab_not_ready(self) -> None:
        rt = _FakeRuntime(["f_init", "f_next"])
        vision = SimpleNamespace(
            tool_tab_ready=False,
            is_tool_visible=lambda _f: self.fail("should not inspect tool tab when tool_tab_ready is False"),
        )
        res = fs.confirm_cast_entered(rt, vision, initial_frame="f_pre")
        self.assertEqual(res.status, "confirmed")
        self.assertEqual(res.frame, "f_pre")
        self.assertEqual(rt.sleeps, [])
        self.assertEqual(rt._idx, 0)

    def test_wait_for_bite_popup_reset_and_escape(self) -> None:
        reset_calls = [0]
        popup_calls = [0]
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,
            detect_bite=lambda f: SimpleNamespace(scale=1.0) if f == "bite" else None,
        )
        detector = SimpleNamespace(detect=lambda _f: None)

        def _dismiss(_rt, _f):
            popup_calls[0] += 1
            return (True, "after_popup")

        hooks = fs.FishingRuntimeHooks(
            has_fishing_blocking_popup_cue=lambda f: f == "social",
            dismiss_fishing_blocking_popup=_dismiss,
        )
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.7).monotonic):
            res = fs.wait_for_bite(
                _FakeRuntime(["f1", "social", "bite"]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame="f0",
                bite_timeout=20.0,
                reset_escape=lambda: reset_calls.__setitem__(0, reset_calls[0] + 1),
                hooks=hooks,
            )
        self.assertEqual(res.status, "bite")
        self.assertEqual(popup_calls[0], 1)
        self.assertEqual(reset_calls[0], 1)

        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            esc = fs.wait_for_bite(
                _FakeRuntime(["f1", "f2"]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame="f0",
                bite_timeout=20.0,
                check_escape=lambda f, _now, _start: f == "f2",
                hooks=fs.FishingRuntimeHooks(has_fishing_blocking_popup_cue=lambda _f: False),
            )
        self.assertEqual(esc.status, "escaped")

    def test_wait_for_bite_tab_return_stamina_and_network_guard(self) -> None:
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: True,
            detect_bite=lambda _f: None,
        )
        detector = SimpleNamespace(detect=lambda _f: None)
        rt_tab = _FakeRuntime(["f1", "f2", "f3", "f4", "f5"])
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(1.0).monotonic):
            res = fs.wait_for_bite(
                rt_tab,
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=True, hud_visible=True, hunger_zero=True),
                initial_frame="f0",
                bite_timeout=10.0,
                hooks=fs.FishingRuntimeHooks(has_fishing_blocking_popup_cue=lambda _f: False),
            )
        self.assertEqual(res.status, "stamina")
        self.assertTrue(res.cast_cancelled)
        self.assertLessEqual(rt_tab._idx, 4)

        guard = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: SimpleNamespace(fatal=True, message="断线超时", status="failed", recovered=False, frame=None)
        )
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.6).monotonic):
            net_res = fs.wait_for_bite(
                _FakeRuntime(["f1", "f2", "f3"]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame="f0",
                bite_timeout=20.0,
                network_guard=guard,
                hooks=fs.FishingRuntimeHooks(has_fishing_blocking_popup_cue=lambda _f: False),
            )
        self.assertEqual(net_res.status, "network_failed")
        self.assertEqual(net_res.network_error, "断线超时")

    def test_settle_catch_outcome_records_new_and_incomplete_outcomes(self) -> None:
        counts: Counter[str] = Counter()
        rt = _FakeRuntime()
        vision = SimpleNamespace()
        detector = SimpleNamespace(detect=lambda _f: None)
        res_inc = fs.settle_catch_outcome(
            rt, vision, detector, reel_outcome="timeout", cast_idx=2, red_pauses=1,
            record_harvest=True, harvest_counts=counts,
            incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}）。",
        )
        self.assertEqual(res_inc.outcome, "miss")
        self.assertTrue(any("收线未完成" in m for m in rt.logs))

        hooks_new = fs.FishingRuntimeHooks(
            inspect_catch_toast_rarity=lambda _tf: ("rare", (10, 20, 30)),
            finish_catch_dialogue=lambda *_a, **_kw: SimpleNamespace(name="蓝鳍鱼", is_radiant=True),
        )
        res_new = fs.settle_catch_outcome(
            rt, vision, detector, reel_outcome="new_catch", cast_idx=3, red_pauses=2,
            record_harvest=True, harvest_counts=counts, new_catch_log_suffix="，自动关闭气泡", hooks=hooks_new,
        )
        self.assertEqual(res_new.outcome, "caught")
        self.assertFalse(res_new.stopped)
        self.assertEqual(res_new.last_catch_info, ("蓝鳍鱼", "rare", (10, 20, 30)))
        self.assertTrue(res_new.last_catch_radiant)
        self.assertTrue(res_new.last_catch_new)
        self.assertTrue(any("自动关闭气泡" in m for m in rt.logs))

    def test_settle_catch_outcome_preserves_caught_and_marks_stopped_during_settlement(self) -> None:
        vision = SimpleNamespace()
        detector = SimpleNamespace(detect=lambda _f: None)

        # Normal catch: stop triggered during OCR settlement.
        rt_norm = _FakeRuntime()
        counts_norm: Counter[str] = Counter()

        def _recognize_and_stop(*_a, **_kw):
            rt_norm.stopped = True
            return SimpleNamespace(name="星光鱼", is_radiant=False)

        hooks_norm = fs.FishingRuntimeHooks(
            inspect_catch_toast_rarity=lambda _tf: ("common", (1, 2, 3)),
            recognize_catch_info=_recognize_and_stop,
        )
        res_norm = fs.settle_catch_outcome(
            rt_norm, vision, detector, reel_outcome="caught", cast_idx=1, red_pauses=0,
            record_harvest=True, harvest_counts=counts_norm, toast_frames=("f_t",), hooks=hooks_norm,
        )
        self.assertEqual(res_norm.outcome, "caught")
        self.assertTrue(res_norm.stopped)
        self.assertFalse(res_norm.last_catch_new)
        self.assertEqual(res_norm.last_catch_info, ("星光鱼", "common", (1, 2, 3)))
        self.assertEqual(dict(counts_norm), {"星光鱼": 1})

        # New-species catch: stop triggered during dialogue dismissal after mutating harvest_counts.
        rt_new = _FakeRuntime()
        counts_new: Counter[str] = Counter()

        def _finish_dialogue_and_stop(*_a, harvest_counts=None, **_kw):
            if harvest_counts is not None:
                harvest_counts["蓝鳍鱼"] += 1
            rt_new.stopped = True
            return SimpleNamespace(name="蓝鳍鱼", is_radiant=True)

        hooks_new = fs.FishingRuntimeHooks(
            inspect_catch_toast_rarity=lambda _tf: ("rare", (10, 20, 30)),
            finish_catch_dialogue=_finish_dialogue_and_stop,
        )
        res_new = fs.settle_catch_outcome(
            rt_new, vision, detector, reel_outcome="new_catch", cast_idx=2, red_pauses=1,
            record_harvest=True, harvest_counts=counts_new, toast_frames=("f_t",), hooks=hooks_new,
        )
        self.assertEqual(res_new.outcome, "caught")
        self.assertTrue(res_new.stopped)
        self.assertTrue(res_new.last_catch_new)
        self.assertTrue(res_new.last_catch_radiant)
        self.assertEqual(res_new.last_catch_info, ("蓝鳍鱼", "rare", (10, 20, 30)))
        self.assertEqual(dict(counts_new), {"蓝鳍鱼": 1})

    def test_runtime_hooks_resolve_derived_before_base_and_fallback_to_base_module(self) -> None:
        base_mod_name = "_test_fishing_hooks_base_mod"
        derived_mod_name = "_test_fishing_hooks_derived_mod"
        empty_sub_mod_name = "_test_fishing_hooks_empty_sub_mod"

        base_eat = lambda *_a, **_kw: ("base", 0, None)
        derived_eat = lambda *_a, **_kw: ("derived", 0, None)

        base_mod = ModuleType(base_mod_name)
        base_mod.perform_safe_eat = base_eat
        derived_mod = ModuleType(derived_mod_name)
        derived_mod.perform_safe_eat = derived_eat
        empty_sub_mod = ModuleType(empty_sub_mod_name)

        BaseCls = type("_BaseAction", (fs.BaseFishingAction,), {"__module__": base_mod_name})
        DerivedCls = type("_DerivedAction", (BaseCls,), {"__module__": derived_mod_name})
        TestSubCls = type("_TestSubAction", (DerivedCls,), {"__module__": empty_sub_mod_name})

        with patch.dict(
            sys.modules,
            {
                base_mod_name: base_mod,
                derived_mod_name: derived_mod,
                empty_sub_mod_name: empty_sub_mod,
            },
        ):
            # Derived module hook takes precedence over base module hook (standard MRO order).
            self.assertIs(DerivedCls._runtime_hooks().perform_safe_eat, derived_eat)
            # Subclass in a module with no hook definitions falls back along MRO to the most-derived defining module.
            self.assertIs(TestSubCls._runtime_hooks().perform_safe_eat, derived_eat)
            # Base class itself resolves its own module hook.
            self.assertIs(BaseCls._runtime_hooks().perform_safe_eat, base_eat)

        # Real action subclass in this test module still resolves patches on the parent action module.
        for mod, action_cls in (
            (f_mod, f_mod.FishingAction),
            (cf_mod, cf_mod.CoastalFishingAction),
            (bf_mod, bf_mod.BazaarBridgeFishingAction),
        ):
            sub_cls = type(f"_TestSub{action_cls.__name__}", (action_cls,), {})
            sentinel = lambda *_a, **_kw: ("patched", 0, None)
            with patch.object(mod, "perform_safe_eat", sentinel):
                self.assertIs(sub_cls._runtime_hooks().perform_safe_eat, sentinel)

    def test_spot_fishing_stop_during_settlement_preserves_catch_accounting(self) -> None:
        class _SpotFakeAdapter(_FakeAdapter):
            capture_requires_foreground = False

            def wait(self, _sec: float, *, restore: bool = False) -> None:
                pass

        class _SpotFakeRuntime(_FakeRuntime):
            display_profile = f_mod.DisplayProfile.WINDOWED
            capture_vertical_scale = 1.0

            def __init__(self):
                super().__init__(["f0"])
                self._adapter = _SpotFakeAdapter()

            def _foreground_input(self):
                return self._adapter

            def diagnostic(self, *_a, **_kw) -> None:
                pass

            def press_key(self, *_a, **_kw) -> None:
                pass

        class _FakeStatsTracker:
            def __init__(self, *_a, **_kw):
                self.fish_rarity: dict[str, str] = {}
                self.recorded: list[tuple[str | None, dict]] = []
                self.finished: dict | None = None

            def try_detect_account(self, *_a, **_kw) -> str:
                return "default"

            def record_catch(self, name, **kw) -> None:
                self.recorded.append((name, kw))

            def finish(self, **kw) -> None:
                self.finished = {**kw, "fish": Counter(kw["fish"])}

        for reel_outcome, expected_fish, expected_is_new in (
            ("caught", "星光鱼", False),
            ("new_catch", "蓝鳍鱼", True),
        ):
            with self.subTest(reel_outcome=reel_outcome):
                rt = _SpotFakeRuntime()
                tracker = _FakeStatsTracker()
                vision = SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)
                coastal_vision = SimpleNamespace(reticle_ready=False)
                food_vision = SimpleNamespace(ready=False)
                detector = SimpleNamespace(detect=lambda _f: None)
                net_ok = SimpleNamespace(fatal=False, recovered=False, status="ok", message="")
                net_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: net_ok)
                bite_res = fs.BiteWaitResult(
                    "bite",
                    bite_hit=SimpleNamespace(scale=1.0, cc_score=0.95, sq_score=0.05),
                    frame="f_bite",
                )
                reel_res = SimpleNamespace(
                    outcome=reel_outcome,
                    red_events=1,
                    dialogue_frame="f_dlg",
                    catch_toast_frames=("f_toast",),
                    toast_detected=True,
                )

                def _recognize_and_stop(*_a, **_kw):
                    rt.stopped = True
                    return SimpleNamespace(name=expected_fish, is_radiant=False)

                def _finish_dialogue_and_stop(*_a, harvest_counts=None, **_kw):
                    if harvest_counts is not None:
                        harvest_counts[expected_fish] += 1
                    rt.stopped = True
                    return SimpleNamespace(name=expected_fish, is_radiant=True)

                argv = SimpleNamespace(
                    node_name="Fishing",
                    custom_action_param=json.dumps(
                        {"max_casts": 5, "auto_aim": False, "auto_eat": False, "record_harvest": True}
                    ),
                )
                with (
                    patch.object(f_mod, "Runtime", return_value=rt),
                    patch.object(f_mod, "FishingVision", return_value=vision),
                    patch.object(f_mod, "CoastalVision", return_value=coastal_vision),
                    patch.object(f_mod, "CoastalAdaptiveTracker", return_value=SimpleNamespace()),
                    patch.object(f_mod, "DialogueDetector", return_value=detector),
                    patch.object(f_mod, "FoodVision", return_value=food_vision),
                    patch.object(f_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *_a, **_kw: None)),
                    patch.object(f_mod.NetworkReconnectGuard, "from_context", return_value=net_guard),
                    patch.object(f_mod, "FishingSessionTracker", return_value=tracker),
                    patch.object(f_mod, "has_fishing_blocking_popup_cue", return_value=False),
                    patch.object(f_mod, "_set_left_hold"),
                    patch.object(f_mod, "_shared_confirm_cast_entered", return_value=fs.CastConfirmResult("confirmed", "f_cast")),
                    patch.object(f_mod, "_shared_wait_for_bite", return_value=bite_res),
                    patch.object(f_mod, "run_reel_loop", return_value=reel_res),
                    patch.object(f_mod, "inspect_catch_toast_rarity", return_value=("rare", (10, 20, 30))),
                    patch.object(f_mod, "recognize_catch_info", side_effect=_recognize_and_stop),
                    patch.object(f_mod, "finish_catch_dialogue", side_effect=_finish_dialogue_and_stop),
                    patch("maapetit.agent.telemetry.record_task_metrics"),
                ):
                    result = f_mod.FishingAction().run(object(), argv)

                self.assertFalse(result)
                self.assertIsNotNone(tracker.finished)
                self.assertEqual(tracker.finished["status"], "stopped")
                self.assertEqual(tracker.finished["catches"], 1)
                self.assertEqual(dict(tracker.finished["fish"]), {expected_fish: 1})
                self.assertEqual(tracker.finished["catches"], sum(tracker.finished["fish"].values()))
                self.assertEqual(len(tracker.recorded), 1)
                self.assertEqual(tracker.recorded[0][0], expected_fish)
                self.assertEqual(tracker.recorded[0][1]["is_new"], expected_is_new)

    def test_coastal_first_cast_stop_during_settlement_binds_aim_extra_meta(self) -> None:
        from maapetit.agent.game_keys import GameKeys

        class _CoastalFakeAdapter(_FakeAdapter):
            capture_requires_foreground = False
            bindings = GameKeys()

            def foreground(self) -> bool:
                return True

            def check(self) -> None:
                pass

            def wait(self, _sec: float, *, restore: bool = False) -> None:
                pass

            def _down(self, _binding) -> None:
                pass

            def _up(self, _binding) -> None:
                pass

        class _CoastalFakeRuntime(_FakeRuntime):
            display_profile = cf_mod.DisplayProfile.WINDOWED
            capture_vertical_scale = 1.0

            def __init__(self, frame):
                super().__init__([frame])
                self._adapter = _CoastalFakeAdapter()

            def _foreground_input(self):
                return self._adapter

            def diagnostic(self, *_a, **_kw) -> None:
                pass

            def press_key(self, *_a, **_kw) -> None:
                pass

            def find_text(self, *_a, **_kw):
                return None

        class _CoastalFakeStatsTracker:
            def __init__(self, *_a, **_kw):
                self.fish_rarity: dict[str, str] = {}
                self.new_catches = 0
                self.rarities: list[tuple[str | None, str | None]] = []
                self.last_catches: list[tuple[str | None, dict]] = []
                self.synced: list[dict] = []
                self.flushed = 0
                self.finished: dict | None = None

            def note_catch_rarity(self, name, rarity) -> None:
                self.rarities.append((name, rarity))
                if name and rarity:
                    self.fish_rarity[name] = rarity

            def try_detect_account(self, *_a, **_kw) -> str:
                return "default"

            def note_catch_radiant(self, _name) -> None:
                pass

            def note_last_catch(self, name, **kw) -> None:
                self.last_catches.append((name, kw))

            def sync(self, **kw) -> None:
                self.synced.append({**kw, "fish": Counter(kw["fish"])})

            def flush(self, *, force: bool = False) -> None:
                if force:
                    self.flushed += 1

            def finish(self, **kw) -> None:
                self.finished = {**kw, "fish": Counter(kw["fish"])}

        import numpy as np

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dummy_mask = np.zeros((720, 1280), dtype=np.uint8)
        rt = _CoastalFakeRuntime(dummy_frame)
        tracker = _CoastalFakeStatsTracker()
        action = cf_mod.CoastalFishingAction()
        expected_fish = "星斑鱼"
        fish = SimpleNamespace(
            cx=500.0,
            cy=300.0,
            dist_to_player=320.0,
            area_px=900,
            is_gold=False,
            box=(480, 280, 520, 320),
            source="ai_fish",
            peak_contrast=85.0,
        )
        adaptive_tracker = SimpleNamespace(
            last_ocean_mode="ai_seg",
            fallback_streak=0,
            ema_v=0.0,
            record_patrol_tick=lambda *_a, **_kw: None,
            record_verify_result=lambda **_kw: None,
            record_aim_outcome=lambda *_a, **_kw: None,
        )
        sampler = SimpleNamespace(
            submit=lambda *_a, **_kw: None,
            maybe_capture_lighting_shift=lambda _f: None,
            finish=lambda: None,
        )
        aim_res = SimpleNamespace(status="hit_cast", drop_xy=(500.0, 300.0), cancel_reason=None, frame=None)
        net_ok = SimpleNamespace(fatal=False, recovered=False, status="ok", message="")
        net_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: net_ok)
        submitted_samples: list[dict] = []

        def _fake_submit_aim_samples(*_a, **kw):
            submitted_samples.append(kw)

        def _fake_finish_cast_and_reel(*_a, harvest_counts=None, **_kw):
            if harvest_counts is not None:
                harvest_counts[expected_fish] += 1
            action._last_catch_info = (expected_fish, "rare", (10, 20, 30))
            action._last_catch_radiant = False
            action._last_catch_new = True
            action._last_catch_stopped = True
            rt.stopped = True
            return ("caught", None)

        argv = SimpleNamespace(
            node_name="CoastalFishing",
            custom_action_param=json.dumps(
                {
                    "max_casts": 5,
                    "auto_eat": False,
                    "auto_claim_footprints": False,
                    "record_harvest": True,
                    "target_quality": "all",
                }
            ),
        )
        with ExitStack() as stack:
            for cm in (
                patch.object(cf_mod, "Runtime", return_value=rt),
                patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)),
                patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                patch.object(cf_mod, "CoastalAdaptiveTracker", return_value=adaptive_tracker),
                patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                patch.object(cf_mod, "CoastalSampleCollector", return_value=sampler),
                patch.object(cf_mod.NetworkReconnectGuard, "from_context", return_value=net_guard),
                patch.object(cf_mod, "FishingSessionTracker", return_value=tracker),
                patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                patch.object(cf_mod, "has_fishing_blocking_popup_cue", return_value=False),
                patch.object(cf_mod, "detect_incoming_call_popup", return_value=None),
                patch.object(cf_mod, "segment_open_ocean", return_value=dummy_mask),
                patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                patch.object(cf_mod, "segment_coastal_scene", return_value=(dummy_mask, None)),
                patch.object(cf_mod, "extend_ocean_with_surf", return_value=dummy_mask),
                patch.object(cf_mod, "detect_fish_shadows", return_value=[fish]),
                patch.object(cf_mod, "select_fish_shadows", return_value=[fish]),
                patch.object(cf_mod, "aim_and_cast_reticle", return_value=aim_res),
                patch.object(cf_mod, "submit_aim_samples", side_effect=_fake_submit_aim_samples),
                patch.object(action, "_pitch_to_top_down"),
                patch.object(action, "_verify_fish_multi_angle", return_value=(fish, 0)),
                patch.object(action, "_finish_cast_and_reel", side_effect=_fake_finish_cast_and_reel),
                patch.object(action, "_ensure_stamina", return_value=(True, 0, dummy_frame)),
                patch.object(cf_mod, "relative_camera"),
                patch("maapetit.agent.telemetry.record_task_metrics"),
            ):
                stack.enter_context(cm)
            result = action.run(object(), argv)

        self.assertFalse(result)
        self.assertEqual(len(submitted_samples), 1)
        self.assertEqual(
            submitted_samples[0]["extra_meta"],
            {
                "target_quality": "all",
                "cast_strategy": "center_recheck",
                "ocean_side": "right",
                "ocean_mode": "ai_seg",
            },
        )
        self.assertEqual(submitted_samples[0]["bite_outcome"], "caught")
        self.assertEqual(submitted_samples[0]["catch_name"], expected_fish)
        self.assertEqual(len(tracker.synced), 1)
        self.assertEqual(tracker.synced[0]["casts"], 1)
        self.assertEqual(tracker.synced[0]["catches"], 1)
        self.assertEqual(dict(tracker.synced[0]["fish"]), {expected_fish: 1})
        self.assertEqual(tracker.flushed, 1)
        self.assertEqual(tracker.new_catches, 1)
        self.assertEqual(len(tracker.last_catches), 1)
        self.assertEqual(tracker.last_catches[0][0], expected_fish)
        self.assertIsNotNone(tracker.finished)
        self.assertEqual(tracker.finished["status"], "stopped")
        self.assertEqual(tracker.finished["catches"], 1)
        self.assertEqual(dict(tracker.finished["fish"]), {expected_fish: 1})


if __name__ == "__main__":
    unittest.main()
