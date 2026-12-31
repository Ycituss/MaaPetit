from unittest.mock import patch

from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator
from obsyc.agent.action.assist.harvest_vision import CreatureCatchObservation


def test_insect_action_and_recognition_are_distinct(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    with patch("obsyc.agent.debug_hud._send_packet") as send, patch.object(
        coord, "resolve_account_key", return_value=None
    ):
        coord.activity("insect")
        attempt = send.call_args.args[0]
        assert attempt["scene"] == "insect" and not attempt["caught"]
        assert "catches" not in attempt
        obs = CreatureCatchObservation("蝴蝶", "insect", "purple", is_new=True)
        coord._apply_observation(None, obs, None)
        event = send.call_args.args[0]
        assert event["caught"] and event["scene"] == "insect"
        assert event["top"] == [("蝴蝶", 1)]
        assert event["catches"] == event["purple"] == event["discoveries"] == 1
        assert "account_key" not in event
        coord.record_assist_fishing_reel(used_background=False)
        assert send.call_args.args[0]["scene"] == "fish"
        send.reset_mock()
        coord._apply_observation(None, obs, None, mode="upgrade")
        send.assert_not_called()
        coord.finish_all()
        assert send.call_args.args[0]["scene"] == "idle"


def test_shore_switch_keeps_separate_session_totals(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    with patch("obsyc.agent.debug_hud._send_packet") as send, patch.object(
        coord, "resolve_account_key", return_value=None
    ):
        insect = CreatureCatchObservation("蝴蝶", "insect", "purple")
        shore = CreatureCatchObservation("椰子螺", "shore", "gold", is_radiant=True)
        coord._apply_observation(None, insect, None)
        coord.activity("shore")
        assert send.call_args.args[0]["scene"] == "shore"
        assert not send.call_args.args[0]["caught"]
        coord._apply_observation(None, shore, None)
        result = send.call_args.args[0]
        assert result["scene"] == "shore" and result["caught"]
        assert result["top"] == [("椰子螺", 1)]
        assert result["catches"] == result["gold"] == result["radiant"] == 1
        assert not result["purple"]
        coord._apply_observation(None, insect, None, mode="upgrade")
        assert send.call_args.args[0] == result
        coord._apply_observation(None, insect, None)
        assert send.call_args.args[0]["top"] == [("蝴蝶", 2)]
        coord.finish_all()

def test_retry_is_bounded_and_next_input_recovers_confirmed_snapshot(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    with patch("obsyc.agent.debug_hud._send_packet") as send, patch(
        "obsyc.agent.debug_hud.time.time_ns", return_value=123000
    ), patch("obsyc.agent.debug_hud._LAST_HARVEST_US", 0):
        coord.activity("shore")
        assert send.call_args.args[0]["sessionId"] == "empty"
        coord._apply_observation(None, CreatureCatchObservation("椰子螺", "shore", "gold"), None)
        confirmed = send.call_args.args[0]
        assert confirmed["at"] == 124
        assert confirmed["sessionId"].startswith("shore-")
        send.reset_mock()
        coord.retry_activity(coord._retry_at - 0.1)
        send.assert_not_called()
        coord.retry_activity(coord._retry_at)
        coord.retry_activity(coord._retry_at + 1)
        send.assert_called_once_with(confirmed, root=tmp_path)
        coord.activity("shore")
        assert send.call_args.args[0] == {**confirmed, "at": 125}
        coord.activity("fish")
        coord.retry_activity(coord._retry_at)
        assert send.call_args.args[0]["scene"] == "fish"
        coord.finish_all()
        send.reset_mock()
        coord.retry_activity(coord._retry_at + 1)
        send.assert_not_called()


def test_late_dialogue_cannot_restore_expired_tracker(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = CreatureCatchObservation("蝴蝶", "insect", "purple")
    upgrade = CreatureCatchObservation("蝴蝶", "insect", "purple", is_new=True)
    with patch("obsyc.agent.debug_hud._send_packet") as send:
        coord._apply_observation(None, obs, None)
        tracker = coord.insect_tracker
        assert tracker is not None
        send.reset_mock()
        with patch("obsyc.agent.action.assist.harvest_ledgers.server_day_key", return_value="2099-01-01"):
            coord.retry_activity(coord._retry_at)
            coord._apply_observation(None, upgrade, None, mode="upgrade")
            send.assert_not_called()
            coord.activity("insect")
            assert send.call_args.args[0]["caught"] is False
        assert tracker.new_catches == 0
        coord.finish_all()


def test_other_scene_account_switch_invalidates_cached_totals(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = CreatureCatchObservation("蝴蝶", "insect", "purple")
    with patch("obsyc.agent.debug_hud._send_packet") as send, patch.object(
        coord, "resolve_account_key", side_effect=["CN:100000001", "CN:100000002", None]
    ):
        coord._apply_observation(None, obs, None)
        first = send.call_args.args[0]
        coord._apply_observation(None, CreatureCatchObservation("椰子螺", "shore", "gold"), None)
        coord.activity("insect")
        assert send.call_args.args[0]["caught"] is False
        coord._apply_observation(None, obs, None)
        current = send.call_args.args[0]
        assert current["catches"] == 1
        assert current["sessionId"] != first["sessionId"]
        assert "CN:" not in str(current)
        coord.finish_all()


def test_activity_binds_run_and_day_without_account_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_OBSYC_RUN_PLAN", '{"schema_version":1,"id":"run-a"}')
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    with patch("obsyc.agent.debug_hud._send_packet") as send, patch(
        "obsyc.agent.action.assist.harvest_ledgers.server_day_key", return_value="2026-12-20"
    ):
        for scene in ("insect", "fish", "shore", "idle"):
            coord.activity(scene)
            packet = send.call_args.args[0]
            assert packet["runId"] == "run-a" and packet["dayKey"] == "2026-12-20"
            assert "account_key" not in packet
