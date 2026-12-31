"""New six-pond records must not silently fall back to a spot or a pond."""

import json

from obsyc.agent import fishing_stats
from obsyc.agent.action.pond_fishing import PondFishing
from obsyc.agent.action.pond_six import SixFishing


def test_same_day_pond_and_six_ponds_keep_separate_mode_totals(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_OBSYC_FISHING_STATS", "1")
    assert PondFishing.stats_mode == "inland_lake"
    assert SixFishing.stats_mode == "six_ponds"
    # The first row represents a historical six-pond session under the old mode.
    for mode, count in [(PondFishing.stats_mode, 1), (SixFishing.stats_mode, 2)]:
        session = fishing_stats.FishingSessionTracker(
            mode, root=tmp_path, meta={"patrol_strategy": "six_ponds"}, min_flush_interval_s=0
        )
        assert session.session_id.startswith(mode + "-")
        for cast in range(1, count + 1):
            session.record_catch("鲫鱼", casts=cast)
        assert session.finish(status="completed", casts=count, catches=count)

    doc = json.loads(fishing_stats.stats_path(tmp_path).read_text(encoding="utf-8"))
    (day,) = doc["days"].values()
    assert day["summary"]["catches"] == doc["totals"]["total_catches"] == 3
    for summary in (day["summary"], doc["totals"]):
        assert {mode: bucket["catches"] for mode, bucket in summary["by_mode"].items()} == {
            "inland_lake": 1,
            "six_ponds": 2,
        }
