from __future__ import annotations

from unittest.mock import patch

from obsyc.agent import debug_hud
from obsyc.agent.harvest_stats import HarvestSessionTracker, harvest_stats_path
from obsyc.agent.file_io import read_json


def test_update_beachcombing_emits_category_and_critical_claw_warning(tmp_path):
    sent: list[dict] = []
    with (
        patch("obsyc.agent.debug_hud.is_active", return_value=True),
        patch("obsyc.agent.debug_hud._send_packet", side_effect=lambda p, **_: sent.append(p) or True),
        debug_hud.debug_hud_scope("obsyc.beachcombing", "Obsyc_Beachcombing", root=tmp_path),
    ):
        debug_hud.update_beachcombing(
            phase="patrolling",
            phase_label="海岸巡逻赶海中",
            detail="沿岸寻目标",
            catches=2,
            max_catches=20,
            attempts=3,
            unconfirmed=1,
            patrol={"ocean_side": "left", "patrol_dir": "ccw", "sprinting": True},
        )
        debug_hud.update_beachcombing(
            phase="claw_warning",
            phase_label="龙虾举钳预警",
            detail="等待放钳",
            target={"kind": "clawed_lobster", "x": 640, "y": 320, "dist_px": 140, "claw_warning": True},
            elapsed_s=1.2,
            timeout_s=8.0,
        )

    beach_packets = [p for p in sent if p.get("category") == "beachcombing"]
    assert len(beach_packets) >= 2
    patrol_pkt = next(p for p in beach_packets if p.get("phase") == "patrolling")
    assert patrol_pkt["mode"] == "beachcombing"
    assert patrol_pkt["beachcombing"]["catches"] == 2
    assert patrol_pkt["beachcombing"]["max_catches"] == 20
    assert patrol_pkt["beachcombing"]["attempts"] == 3
    assert patrol_pkt["beachcombing"]["unconfirmed"] == 1
    assert patrol_pkt["beachcombing"]["patrol"]["patrol_dir"] == "ccw"

    warn_pkt = next(p for p in beach_packets if p.get("phase") == "claw_warning")
    assert warn_pkt["beachcombing"]["target"]["kind"] == "clawed_lobster"
    assert warn_pkt["beachcombing"]["target"]["claw_warning"] is True
    assert warn_pkt["timer"]["elapsed_s"] == 1.2


def test_harvest_tracker_persists_app_version_and_beachcombing_meta(tmp_path):
    tracker = HarvestSessionTracker(
        "shore",
        mode="beachcombing",
        meta={"patrol_direction": "ccw", "confidence_percent": 25, "max_catches": 20},
        app_version="0.3.0-beta.3",
        root=tmp_path,
        min_flush_interval_s=0.0,
    )
    tracker.meta["attempts"] = 4
    tracker.meta["unconfirmed"] = 1
    day_key, session_id = tracker.record_catch("海胆", is_radiant=False, is_new=False)
    tracker.finish(status="completed", stop_reason="done")

    doc = read_json(harvest_stats_path(tmp_path, "default"))
    assert isinstance(doc, dict)
    sessions = doc["kinds"]["shore"]["days"][day_key]["sessions"]
    entry = next(s for s in sessions if s["session_id"] == session_id)
    assert entry["app_version"] == "0.3.0-beta.3"
    assert entry["mode"] == "beachcombing"
    assert entry["meta"]["attempts"] == 4
    assert entry["meta"]["unconfirmed"] == 1
    assert entry["meta"]["patrol_direction"] == "ccw"
