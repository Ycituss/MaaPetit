"""Which account the cooking record and the backpack are opened for, and which one is certain: null where
several are known and none is active. ``several``: where the game may be another one's, and a scan without a UID is not saved.

``obsyc-account/src/account_files.rs`` decides the same for the client, and its tests read the same cases.
Where the two differ, a scan stores what it read for another account than the page shows.
"""

import json
from pathlib import Path

import pytest

from obsyc.agent.shared.current_account import ANY_RECORD, certain_account_key, default_account_key, several_accounts

CASES = json.loads((Path(__file__).parent / "fixtures/account_choice.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[case["about"] for case in CASES])
def test_the_agent_chooses_the_account_the_client_does(case, tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    for name in case["files"]:
        path = config / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    if "current_uid" in case:
        state = json.dumps({"current_uid": case["current_uid"]})
        (config / "account_state.json").write_text(state, encoding="utf-8")
    assert (default_account_key(tmp_path), certain_account_key(tmp_path)) == (case["opened"], case["certain"])
    assert several_accounts(tmp_path) is case.get("several", False)


def test_every_folder_that_says_something_of_an_account_has_a_case_of_its_own():
    """Without one the client is not asked about a folder that only the agent counts, nor the other way round."""
    assert set(ANY_RECORD) <= {case["files"][0].removesuffix("/CN/100000001") for case in CASES if len(case["files"]) == 1}
