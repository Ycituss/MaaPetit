"""End-to-end stamina outcomes with a deterministic clock and synthetic HUD."""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent import diagnostics, fishing_vision, ui_overlays
from obsyc.agent.action import tree_chopping_controls
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.stamina import (
    EatFailure, FoodBagBackoff, FoodStatus, FoodVision, StaminaBlocked, StaminaDepleted,
    StaminaReady, StaminaService, StaminaStopped, StaminaTrigger, ToolIdlePolicy,
)
from obsyc.agent.stamina import engine
from obsyc.agent.task_control import task_time


class RuntimeStub:
    stopped = False
    now = 0.0
    capture_horizontal_scale = 0.75

    def __init__(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.capture = Mock(return_value=self.frame)
        self.press_key = Mock(return_value=True)
        self.find_text = Mock(return_value=None)
        self.ocr = Mock(return_value=[])
        self.click_box = Mock(return_value=True)
        self.log = Mock()
        self.diagnostic = Mock()

    def sleep(self, delay):
        self.now += delay


@pytest.fixture
def session(monkeypatch):
    rt = RuntimeStub()
    monkeypatch.setattr(task_time, "monotonic", lambda: rt.now)
    food = SimpleNamespace(
        ready=True, toast_ready=True, bag_backoff=FoodBagBackoff(),
        inspect=Mock(return_value=FoodStatus(True, True, True)),
        is_hud_visible=Mock(return_value=True), eat_rejected=Mock(return_value=False),
        inspect_resident=Mock(return_value=FoodStatus(True, True, True)),
    )
    return rt, food, StaminaService(rt, food)


@pytest.mark.parametrize("stage", ["step_zero", "pre_eat", "post_z", "external", "resident"])
@pytest.mark.parametrize("miracle", [False, True])
def test_prompt_click_policy(session, stage, miracle):
    rt, food, service = session
    prompt = rt.frame.copy()
    prompt[0, 0] = 1
    question = "奇迹般的美味，确定食用吗？" if miracle else "现在似乎还不是很饿，需要吃饭吗？"
    confirm = (830, 340, 100, 32)
    cancel = (830, 410, 100, 32)

    def ocr(*, roi, frame):
        if frame is not prompt:
            return []
        if roi == engine.OVEREAT_BUBBLE_ROI:
            return [SimpleNamespace(text=question, box=(500, 560, 250, 40))]
        if roi == engine.OVEREAT_CHOICE_ROI:
            return [SimpleNamespace(text="继续食用", box=confirm), SimpleNamespace(text="取消", box=cancel)]
        return []

    rt.ocr.side_effect = ocr
    food.is_hud_visible.side_effect = lambda img: img is not prompt
    food.inspect.side_effect = lambda img: FoodStatus(img is not prompt, img is rt.frame, True)
    full = rt.frame.copy()
    rt.capture.return_value = full
    if stage == "external":
        assert ui_overlays.dismiss_blocking_popup(rt, prompt, max_steps=1)[0]
    elif stage == "resident":
        service.tick_resident(rt.frame, 1.0, is_hud_clear=lambda _: True)
        tick = service.tick_resident(prompt, 1.3, is_hud_clear=lambda _: False)
        assert tick.blocked and tick.acted
        assert rt.now == 0
    else:
        if stage == "pre_eat":
            rt.capture.side_effect = iter([prompt, full, full, full])
        elif stage == "post_z":
            rt.capture.side_effect = iter([rt.frame, prompt, full, full])
        result = service.ensure(
            prompt if stage == "step_zero" else rt.frame,
            policy=ToolIdlePolicy(is_idle=food.is_hud_visible), force_eat=stage == "step_zero",
        )
        assert isinstance(result, StaminaReady)
        assert result.eats_added == int(miracle)
        assert rt.press_key.call_count == int(stage == "post_z")
    assert [call.args[0] for call in rt.click_box.call_args_list] == [confirm if miracle else cancel]


def test_depletion_and_manual_stop_do_not_generate_evidence(session):
    rt, food, service = session
    policy = ToolIdlePolicy()
    food.inspect.return_value = FoodStatus(True, True, False)
    assert isinstance(service.ensure(rt.frame, policy=policy), StaminaDepleted)
    assert rt.capture.call_count == 1
    assert isinstance(service.ensure(rt.frame, policy=policy, trigger=StaminaTrigger.VITALITY), StaminaDepleted)
    service.auto_eat = False
    assert isinstance(service.ensure(rt.frame, policy=policy), StaminaDepleted)
    rt.stopped = True
    assert isinstance(service.ensure(rt.frame, policy=policy), StaminaStopped)
    rt.diagnostic.assert_not_called()
    rt.press_key.assert_not_called()


def test_timeout_writes_redacted_image_and_metadata(session, tmp_path, monkeypatch):
    import json
    rt, _, service = session
    rt.frame[:] = 255
    monkeypatch.setattr(diagnostics, "data_directory", lambda _: tmp_path)
    monkeypatch.setattr(diagnostics, "write_message", lambda *_: None)
    rt._evidence = diagnostics.FailureEvidence()
    rt.diagnostic = Runtime.diagnostic.__get__(rt)
    release = Mock()
    result = service.ensure(rt.frame, policy=ToolIdlePolicy(is_idle=lambda _: False, release_controls=release))
    assert isinstance(result, StaminaBlocked)
    assert rt.now == pytest.approx(13.2)
    assert release.call_count == 2
    assert service.metrics.stop_code == "pre_eat_timeout"
    assert service.metrics.summary()["eat_failure_reason"] == "eat_tool_busy"
    assert service.metrics.counts["timeout_tool_busy"] == 3
    rt.press_key.assert_not_called()
    records = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.rglob("*.json")]
    assert {record["stage"] for record in records} == {"pre_eat_timeout", "pre_eat_failed"}
    for record in records:
        assert record["details"]["sent"] == 0
        path = tmp_path / "debug" / record["image"]
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        for x, y, w, h in diagnostics.uid_boxes(1280, 720):
            assert image[y + h // 2, x + w // 2].max() < 10
        assert image[0, 0].min() > 245
    assert rt.frame.min() == 255


@pytest.mark.parametrize("sent", [False, True])
def test_failed_press_and_unchanged_configured_slot_are_abnormal(session, sent):
    rt, food, service = session
    rt.press_key.return_value = sent
    result = service.ensure(rt.frame, policy=ToolIdlePolicy())
    assert isinstance(result, StaminaBlocked)
    assert result.failure == (EatFailure.RECOVERY if sent else EatFailure.KEY)
    assert service.metrics.counts["press_attempts"] == 2
    assert service.metrics.blocked
    rt.diagnostic.assert_called_once()
    assert rt.diagnostic.call_args.kwargs["image"] is rt.frame


def test_backoff_requires_two_recovered_frames_and_is_shared(session):
    rt, food, service = session
    food.bag_backoff.openings = 3
    assert service.resident.backoff is food.bag_backoff
    assert isinstance(service.ensure(rt.frame, policy=ToolIdlePolicy()), StaminaBlocked)
    rt.press_key.assert_not_called()
    food.inspect.return_value = FoodStatus(True, False, True)
    service.ensure(rt.frame, policy=ToolIdlePolicy())
    assert food.bag_backoff.paused
    service.ensure(rt.frame, policy=ToolIdlePolicy())
    assert not food.bag_backoff.paused


def test_axe_policy_uses_rejection_and_case_insensitive_toast(session):
    rt, food, service = session
    food.metrics = service.metrics
    food.eat_rejected.return_value = True
    adapter = SimpleNamespace(release=Mock())
    ok, count, _ = tree_chopping_controls.ensure_stamina(
        rt, adapter, SimpleNamespace(tool_tab_ready=False), food, rt.frame, auto_eat=True, force_eat=True,
    )
    assert not ok and count == 0 and service.metrics.failure == EatFailure.REJECTED
    rt.press_key.assert_not_called()
    rt.find_text.side_effect = lambda words, **kw: "Out of strength" if kw["ignore_case"] else None
    assert ui_overlays.has_no_stamina_toast(rt, rt.frame)


def test_ultrawide_hud_and_map_use_current_geometry(session):
    rt, _, _ = session
    vision = FoodVision(runtime=rt)
    assert vision.horizontal_scale() == 0.75
    rt.capture_horizontal_scale = 0.8
    assert vision.horizontal_scale() == 0.8
    rt.frame[655:707, 473:807] = (59, 64, 65)
    assert ui_overlays.is_map_overlay_frame(rt.frame)
    assert fishing_vision.is_map_overlay_frame(rt.frame)


@pytest.mark.parametrize("mode", ["coastal", "bazaar", "inland"])
@pytest.mark.parametrize("empty", [False, True])
def test_fishing_task_result_and_ledger(session, monkeypatch, mode, empty, tmp_path):
    from obsyc.agent.action import bazaar_bridge_fishing as bazaar
    from obsyc.agent.action import coastal_fishing as coastal
    from obsyc.agent.action import inland_lake_fishing as inland
    from obsyc.agent import telemetry
    from obsyc.agent.fishing_stats import FishingSessionTracker
    from obsyc.agent.game_keys import GameKeys
    from obsyc.agent.game_view import DisplayProfile
    from obsyc.agent.network_recovery import NetworkOk

    rt, food, service = session
    food.metrics = service.metrics
    food.inspect.return_value = FoodStatus(True, True, not empty)
    food.eat_rejected.return_value = not empty
    tracker = FishingSessionTracker(mode, record_harvest=False, root=tmp_path)
    finish = Mock(wraps=tracker.finish)
    monkeypatch.setattr(tracker, "finish", finish)
    monkeypatch.setattr(tracker, "try_detect_account", Mock(return_value="default"))
    summary = Mock()
    monkeypatch.setattr(telemetry, "record_task_metrics", summary)
    module = {"inland": inland, "coastal": coastal, "bazaar": bazaar}[mode]
    monkeypatch.setattr(module, "ensure_fishing_rod_equipped", lambda *a, **kw: True)
    fish = SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)
    cast = SimpleNamespace(reticle_ready=True)
    dialogue = SimpleNamespace(detect=lambda _: None)
    net = SimpleNamespace(check_and_recover=lambda *a, **kw: NetworkOk(frame=rt.frame))
    if mode == "inland":
        from tests.test_tree_chopping import _VirtualTileWorld
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -4, -1)}, start_xy=(0.0, 0.0),
            axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
        )
        world.diagnostic = rt.diagnostic
        world.sleep = rt.sleep
        world.ocr = rt.ocr
        monkeypatch.setattr(inland, "relative_camera", Mock(return_value=True))
        monkeypatch.setattr("obsyc.agent.navigation.controller.relative_camera", Mock(return_value=True))
        result = inland.run_inland_lake_fishing(
            world, world, {"route_end_mode": "stop", "max_grid_steps": 30, "no_catch_stop_minutes": 0},
            fishing_vision=fish, coastal_vision=cast, food_vision=food, dialogue_detector=dialogue,
            network_guard=net, fish_detector_fn=lambda _: [], stats_tracker=tracker,
        )
        success = result.succeeded
    else:
        adapter = SimpleNamespace(
            bindings=GameKeys(), check=Mock(), release=Mock(), release_key=Mock(),
            foreground=lambda: True, _down=Mock(), _up=Mock(),
        )
        rt.display_profile = DisplayProfile.WINDOWED
        rt.capture_vertical_scale = 1.0
        rt.controller = object()
        rt._foreground_input = lambda: adapter
        for name, value in (
            ("Runtime", rt), ("FishingVision", fish), ("CoastalVision", cast),
            ("FoodVision", food), ("DialogueDetector", dialogue), ("CoastalSampleCollector", Mock()),
            ("FishingSessionTracker", tracker),
        ):
            monkeypatch.setattr(module, name, Mock(return_value=value))
        monkeypatch.setattr(module, "pitch_to_top_down", Mock())
        monkeypatch.setattr(module.NetworkReconnectGuard, "from_context", Mock(return_value=net))
        if mode == "coastal":
            action = coastal.CoastalFishingAction()
            ocean = rt.frame[:, :, 0]
            monkeypatch.setattr(coastal, "segment_open_ocean", Mock(return_value=ocean))
            monkeypatch.setattr(coastal, "segment_coastal_scene", Mock(return_value=(ocean, ocean)))
            monkeypatch.setattr(coastal, "detect_ocean_side", Mock(return_value="left"))
        else:
            action = bazaar.BazaarBridgeFishingAction()
            pose = SimpleNamespace(x=-255.0, y=-210.0, yaw_deg=0.0, keyframe="test", inliers=40)
            monkeypatch.setattr(bazaar, "BazaarBridgeLocalizer", Mock(return_value=SimpleNamespace(ready=True)))
            action._acquire_initial_pose = Mock(return_value=pose)
            action._navigate_to_spot = Mock(return_value=pose)
        success = action.run(object(), SimpleNamespace(node_name=mode, custom_action_param="{}"))
    assert success is empty
    assert finish.call_args.kwargs["status"] == ("completed" if empty else "interrupted")
    metrics = summary.call_args.kwargs
    assert metrics["stop_reason"] == ("stamina_exhausted" if empty else "pre_eat_timeout")
    assert metrics["eat_failure_reason"] == ("eat_food_empty" if empty else "eat_rejected")
    assert rt.diagnostic.call_count == (0 if empty else 2)


def test_lingering_zero_is_ignored_but_new_tool_toast_overrides_grace(session):
    rt, food, service = session
    service.metrics.grace_until = 5.0
    assert not service.low_signal(rt.frame)
    food.inspect.return_value = FoodStatus(True, True, True, low_stamina_toast=True)
    assert service.low_signal(rt.frame)
    food.inspect.return_value = FoodStatus(True, True, True)
    rt.now = 5.0
    assert service.low_signal(rt.frame)


def test_step_zero_miracle_confirm_waits_for_full_eat_animation(session):
    rt, food, service = session
    prompt = rt.frame.copy()
    prompt[0, 0] = 1
    anim = rt.frame.copy()
    anim[0, 0] = 2
    full = rt.frame.copy()
    full[0, 0] = 3
    confirm = (830, 340, 100, 32)

    def ocr(*, roi, frame):
        if frame is prompt and roi == engine.MIRACLE_MODAL_ROI:
            return [
                SimpleNamespace(text="难得烹饪出奇迹般的美味，确认食用？", box=(420, 300, 360, 40)),
                SimpleNamespace(text="确定", box=confirm),
            ]
        return []

    rt.ocr.side_effect = ocr
    # Eating animation keeps the HUD hidden for ~2.4s (> OVEREAT_TOAST_COOLDOWN_S=1.2s, < settle_timeout_s=4.2s).
    rt.capture.side_effect = [anim, anim, anim, anim, anim, anim, full, full]
    food.is_hud_visible.side_effect = lambda img: img is full
    food.inspect.side_effect = lambda img: FoodStatus(img is full, False, True)
    result = service.ensure(
        prompt, policy=ToolIdlePolicy(is_idle=food.is_hud_visible), force_eat=True,
    )
    assert isinstance(result, StaminaReady)
    assert result.eats_added == 1
    assert rt.press_key.call_count == 0
    assert [call.args[0] for call in rt.click_box.call_args_list] == [confirm]


def test_resident_skips_prompt_ocr_during_unrelated_npc_dialogue(session):
    rt, food, service = session
    npc_frame = rt.frame.copy()
    npc_frame[0, 0] = 9
    food.is_hud_visible.return_value = False
    food.inspect_resident.return_value = FoodStatus(False, False, False)
    tick = service.tick_resident(
        npc_frame, 10.0, is_hud_clear=lambda _: False, dialogue_visible=True,
    )
    assert not tick.acted
    assert rt.ocr.call_count == 0
    assert rt.click_box.call_count == 0


def _make_hud_frame(vision: FoodVision, *, with_z: bool = True, digit: int | None = None) -> np.ndarray:
    from obsyc.agent.stamina import portable

    frame = np.full((720, 1280, 3), (74, 90, 80), dtype=np.uint8)
    if with_z and vision._z_tpl is not None:
        key = vision._z_tpl
        frame[592 : 592 + key.shape[0], 1080 : 1080 + key.shape[1]] = key
        # Populate a food icon region above [Z] so it does not match empty placeholder.
        frame[556:586, 1076:1108] = (40, 140, 210)
        if digit == 0 and vision._zero_shape is not None:
            zh, zw = vision._zero_shape.shape[:2]
            frame[564 : 564 + zh, 1025 : 1025 + zw][vision._zero_shape > 0] = (45, 125, 240)
        elif digit is not None:
            kx = 1080 + key.shape[1] // 2
            ky = 592 + key.shape[0] // 2
            x0 = kx - 87 + 20
            y0 = ky - 51 + 13
            glyph = portable._GLYPHS[digit]
            color = (45, 125, 240) if digit <= 6 else (245, 245, 245)
            frame[y0 : y0 + 16, x0 : x0 + 12][glyph > 0] = color
    return frame


@pytest.mark.parametrize("trigger,expected_source,expected_label", [
    (StaminaTrigger.TOAST, "toast", "力气不足提示"),
    (StaminaTrigger.HUNGER, "hunger_zero", "体力归零"),
])
def test_hidden_hud_timeout_never_presses_z_and_records_hud_probe_and_source(
    monkeypatch, trigger, expected_source, expected_label,
):
    rt = RuntimeStub()
    rt.capture_horizontal_scale = 1.0
    monkeypatch.setattr(task_time, "monotonic", lambda: rt.now)
    vision = FoodVision(runtime=rt)
    hidden = _make_hud_frame(vision, with_z=False)
    rt.frame = hidden
    rt.capture.return_value = hidden
    service = StaminaService(rt, vision)

    if trigger == StaminaTrigger.HUNGER:
        initial = _make_hud_frame(vision, with_z=True, digit=0)
        assert vision.inspect(initial).hunger_zero
        result = service.ensure(
            initial,
            policy=ToolIdlePolicy(is_idle=lambda _: True, label="测试任务"),
            trigger=trigger,
        )
    else:
        result = service.ensure(
            hidden,
            policy=ToolIdlePolicy(is_idle=lambda _: True, label="测试任务"),
            trigger=trigger,
        )

    assert isinstance(result, StaminaBlocked)
    assert result.failure == EatFailure.HIDDEN
    rt.press_key.assert_not_called()
    assert rt.now == pytest.approx(13.2)
    assert [call.args[0] for call in rt.diagnostic.call_args_list] == ["pre_eat_timeout", "pre_eat_failed"]

    final_reason = rt.diagnostic.call_args_list[-1].args[1]
    assert f"触发来源：{expected_label}" in final_reason

    final_details = rt.diagnostic.call_args_list[-1].kwargs["details"]
    assert final_details["source"] == expected_source
    assert final_details["sent"] == 0
    assert final_details["hud_visible"] is False
    assert final_details["tool_idle"] is True
    probe = final_details["hud_probe"]
    assert probe["ready"] is True
    assert probe["z_cc"] < probe["z_cc_thr"]
    assert probe["z_cc_thr"] == 0.80
    assert probe["z_sq_thr"] == 0.78
    assert probe["h_scale"] == 1.0
    assert len(probe["z_roi"]) == 4
    # Must stay within diagnostics.brief's 24-key cap so hud_probe is never truncated.
    briefed = diagnostics.brief(final_details)
    assert "hud_probe" in briefed


def test_portable_food_autohide_records_portable_source_and_hud_probe(monkeypatch):
    rt = RuntimeStub()
    rt.capture_horizontal_scale = 1.0
    monkeypatch.setattr(task_time, "monotonic", lambda: rt.now)
    vision = FoodVision(runtime=rt)
    low_frame_1 = _make_hud_frame(vision, with_z=True, digit=6)
    low_frame_2 = _make_hud_frame(vision, with_z=True, digit=6)
    hidden = _make_hud_frame(vision, with_z=False)

    rt.capture.return_value = hidden
    service = StaminaService(rt, vision)
    policy = ToolIdlePolicy(is_idle=lambda _: True, label="测试巡回")

    rt.now = 1.0
    assert service.try_portable_food(low_frame_1, policy=policy, allow_eat=False) is None
    rt.now = 1.2
    result = service.try_portable_food(low_frame_2, policy=policy, allow_eat=True)

    assert isinstance(result, StaminaBlocked)
    assert result.failure == EatFailure.HIDDEN
    rt.press_key.assert_not_called()
    assert [call.args[0] for call in rt.diagnostic.call_args_list] == ["pre_eat_timeout", "pre_eat_failed"]
    final_reason = rt.diagnostic.call_args_list[-1].args[1]
    assert "触发来源：便携低体力读数" in final_reason
    assert "力气不足提示" not in final_reason
    final_details = rt.diagnostic.call_args_list[-1].kwargs["details"]
    assert final_details["source"] == "portable_gauge"
    assert final_details["hud_probe"]["ready"] is True
    assert final_details["hud_probe"]["z_cc"] < 0.80


def test_ensure_handles_portable_trigger_explicitly(monkeypatch):
    rt = RuntimeStub()
    rt.capture_horizontal_scale = 1.0
    monkeypatch.setattr(task_time, "monotonic", lambda: rt.now)
    vision = FoodVision(runtime=rt)
    low_1 = _make_hud_frame(vision, with_z=True, digit=6)
    low_2 = _make_hud_frame(vision, with_z=True, digit=6)
    restored = _make_hud_frame(vision, with_z=True, digit=9)

    eaten = {"done": False}
    rt.press_key.side_effect = lambda *_a, **_kw: eaten.__setitem__("done", True) or True
    rt.capture.side_effect = lambda: restored.copy() if eaten["done"] else low_2.copy()

    service = StaminaService(rt, vision)
    policy = ToolIdlePolicy(is_idle=lambda _: True, label="测试巡回")

    rt.now = 1.0
    first = service.ensure(low_1, policy=policy, trigger=StaminaTrigger.PORTABLE)
    assert isinstance(first, StaminaReady) and first.eats_added == 0
    rt.now = 1.2
    second = service.ensure(low_2, policy=policy, trigger=StaminaTrigger.PORTABLE)
    assert isinstance(second, StaminaReady) and second.eats_added == 1


def test_food_vision_diagnose_hud_edge_inputs_and_ultrawide(tmp_path):
    vision = FoodVision()
    visible = _make_hud_frame(vision, with_z=True)
    hidden = _make_hud_frame(vision, with_z=False)

    vis_probe = vision.diagnose_hud(visible)
    hid_probe = vision.diagnose_hud(hidden)
    assert vis_probe["ready"] is True
    assert vis_probe["z_cc"] >= 0.80
    assert vis_probe["z_sq"] >= 0.78
    assert hid_probe["ready"] is True
    assert hid_probe["z_cc"] < 0.80

    # Unready detector without templates reports ready=False cleanly.
    unready = FoodVision(image_root=tmp_path)
    assert unready.diagnose_hud(visible) == {"ready": False, "h_scale": 1.0}

    # Malformed / non-BGR / non-uint8 inputs must never raise cv2.error.
    for bad in (
        None,
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((720, 1280, 4), dtype=np.uint8),
        np.zeros((720, 1280, 3), dtype=np.float32),
    ):
        assert vision.diagnose_hud(bad) == {"ready": True, "h_scale": 1.0}  # type: ignore[arg-type]

    # Ultrawide horizontal scale must report squeezed ROI and 3-decimal h_scale consistently.
    uw_vision = FoodVision(horizontal_scale_fn=lambda: 0.74444)
    uw_probe = uw_vision.diagnose_hud(hidden)
    uw_bad_probe = uw_vision.diagnose_hud(np.zeros((100, 100, 3), dtype=np.uint8))
    assert uw_probe["h_scale"] == 0.744
    assert uw_bad_probe["h_scale"] == 0.744
    assert uw_probe["z_roi"] != vis_probe["z_roi"]


@pytest.mark.parametrize("err", [
    RuntimeError("cv2 glitch"),
    ValueError("bad shape"),
    TypeError("bad frame"),
    AttributeError("missing attr"),
    cv2.error("opencv failure"),
])
def test_hud_probe_catches_narrow_diagnostic_errors(monkeypatch, err):
    from obsyc.agent.stamina.recovery import RecoveryGuard

    rt = RuntimeStub()
    vision = FoodVision(runtime=rt)
    guard = RecoveryGuard(rt, vision, ToolIdlePolicy())

    monkeypatch.setattr(vision, "diagnose_hud", Mock(side_effect=err))
    assert guard._hud_probe(rt.frame) is None


@pytest.mark.parametrize("exc_factory", [
    lambda: __import__("obsyc.agent.task_control", fromlist=["TaskStopped"]).TaskStopped("stopped"),
    lambda: __import__("obsyc.agent.task_control", fromlist=["FocusLost"]).FocusLost(),
    lambda: __import__("obsyc.agent.navigation.models", fromlist=["GameWindowClosed"]).GameWindowClosed("closed"),
])
def test_hud_probe_propagates_control_flow_errors(monkeypatch, exc_factory):
    from obsyc.agent.stamina.recovery import RecoveryGuard

    rt = RuntimeStub()
    vision = FoodVision(runtime=rt)
    guard = RecoveryGuard(rt, vision, ToolIdlePolicy())
    exc = exc_factory()

    monkeypatch.setattr(vision, "diagnose_hud", Mock(side_effect=exc))
    with pytest.raises(type(exc)):
        guard._hud_probe(rt.frame)


def test_hud_probe_handles_duck_typed_vision_and_non_dict_return():
    from obsyc.agent.stamina.recovery import RecoveryGuard

    rt = RuntimeStub()
    duck_bad = SimpleNamespace(
        ready=True, toast_ready=False,
        inspect=lambda _: FoodStatus(False, False, False),
        is_hud_visible=lambda _: False,
        eat_rejected=lambda _: False,
        diagnose_hud=lambda _: "not-a-dict",
    )
    assert RecoveryGuard(rt, duck_bad, ToolIdlePolicy())._hud_probe(rt.frame) is None

    duck_ok = SimpleNamespace(
        ready=True, toast_ready=False,
        inspect=lambda _: FoodStatus(False, False, False),
        is_hud_visible=lambda _: False,
        eat_rejected=lambda _: False,
        diagnose_hud=lambda _: {"ready": True, "z_cc": 0.41},
    )
    assert RecoveryGuard(rt, duck_ok, ToolIdlePolicy())._hud_probe(rt.frame) == {"ready": True, "z_cc": 0.41}
