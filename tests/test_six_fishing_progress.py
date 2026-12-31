"""The six-pond task and its interval notification options share the app contract."""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_six_progress_only_in_fishing_and_disabled_by_default():
    ui = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())
    options = ui["option"]
    key = "SixFishing_IntervalNotify"
    assert [task["name"] for task in ui["task"] if key in task["option"]] == ["six_fishing"]
    switch = options[key]
    assert switch["advanced"] and switch["default_case"] == "No"
    cases = {case["name"]: case for case in switch["cases"]}
    assert cases["Yes"]["option"] == ["SixFishing_IntervalMinutes"]
    assert "option" not in cases["No"]
    assert all("pipeline_override" not in case for case in cases.values())
    minutes = options["SixFishing_IntervalMinutes"]["inputs"][0]
    assert minutes["name"] == "minutes" and minutes["default"] == "30"
    for text in ["1", "30", "9999"]:
        assert re.fullmatch(minutes["verify"], text)
    for text in ["0", "10000", "-1", ""]:
        assert not re.fullmatch(minutes["verify"], text)
