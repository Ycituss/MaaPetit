"""Which ingredients the scan at the stove rules out, by the marks of the account whose game it is.

``fixtures/records/marks.json`` has the marks as the host leaves them in the file (``stored``); it is played on the real host
(``obsyc-web/src/cases.rs``) and by the pages (``client/tests/recordCases.test.ts``). That a thing in the handbooks of the client has the
number of the material that it is, and a flower the one in ``resource/data/flower_ids.json``, is held by the client's ``handbookIds.test.ts``.
"""

import json
from pathlib import Path

import pytest

from obsyc.agent.cooking.collected import not_collected
from obsyc.agent.cooking.record import merge_inventory_levels, read_record, record_path
from obsyc.agent.shared.account_files import account_file
from obsyc.agent.shared.marks import load_flower_ids, read_marks
from obsyc.agent.shared.materials import load_materials

CASE = json.loads((Path(__file__).parent / "fixtures/records/marks.json").read_text(encoding="utf-8"))
SAVED, MORE, _WITH_OLD_LISTS, LATER = (exchange["stored"] for exchange in CASE if "stored" in exchange)
KEY = "CN:500000001"
SINCE = "2026-12-25T00:00:00Z"


def all_of(*categories: str, but: tuple[int, ...] = ()) -> frozenset[int]:
    return frozenset(material.id for material in load_materials().values() if material.category in categories) - {*but}


def mark(root: Path, whole: dict[str, bool], **things: list[str]) -> None:
    write(account_file("marks", KEY, root), {"schema_version": 1, "marks": {name: dict.fromkeys(ids, SINCE) for name, ids in things.items()}, "whole": whole})


def write(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")


def test_what_the_host_saved_rules_out_what_is_not_marked(tmp_path):
    path, content = SAVED
    write(tmp_path / path, content)
    # The game showed all of the crops, and of the flowers that there is none. Furniture is no ingredient, and forage is in no handbook.
    assert not_collected(KEY, tmp_path) == all_of("aquatic", "coastal", but=(41002, 41006)) | all_of("crop", but=(30214,)) | all_of("flower")
    # Then it said that there are more fish than are marked, with a name that nobody could read: one that is not marked may be in the bag
    path, content = MORE
    write(tmp_path / path, content)
    assert not_collected(KEY, tmp_path) == all_of("crop", but=(30214,)) | all_of("flower")
    path, content = LATER
    write(tmp_path / path, content)
    # A mark that only a later version can read says all the same that the thing is collected
    assert not_collected(KEY, tmp_path) == all_of("aquatic", "coastal", but=(41002, 41010))


def test_a_flower_is_found_by_our_name_for_it_and_by_the_one_from_before(tmp_path):
    mark(tmp_path, {"flower": True}, flower=["lily:white", "daisy:champagne", "a flower of a later version"])
    assert not_collected(KEY, tmp_path) == all_of("flower", but=(50195, 56203))
    assert {*load_flower_ids().values()} == all_of("flower")


@pytest.mark.parametrize("whole, creatures", [
    ({}, []),
    ({"creature": False}, ["41002"]),
    ({"creature": False, "creature/fish": True}, ["41002"]),
    ({"creature": True}, ["44062"]),
    ({"creature": True, "creature/shore": False, "crop": False}, ["41002"]),
], ids=["nobody marked anything", "a scan saw one", "the game showed only one of the two pages", "only insects were ticked so far", "the pages had more than is marked"])
def test_what_nobody_knows_is_not_ruled_out(tmp_path, whole, creatures):
    mark(tmp_path, whole, creature=creatures, crop=["30215"])
    assert not_collected(KEY, tmp_path) == frozenset()


def test_the_fish_and_the_shore_are_known_once_the_game_showed_both(tmp_path):
    mark(tmp_path, {"creature": False, "creature/fish": True, "creature/shore": True}, creature=["41002", "44062"])
    assert not_collected(KEY, tmp_path) == all_of("aquatic", "coastal", but=(41002,))


def test_the_list_in_the_cooking_record_of_an_earlier_version_counts_until_there_are_marks(tmp_path):
    listed = {"items": ["41002", "30220"], "categories": ["aquatic", "crop", "land"], "source": "album", "updated_at": None}
    write(record_path(KEY, tmp_path), {"schema_version": 1, "cooking_level": None, "recipes": {}, "inventory": None, "collected": listed, "updated_at": None})
    known = all_of("aquatic", but=(41002,)) | all_of("crop", but=(30220,))
    assert not_collected(KEY, tmp_path) == known
    merge_inventory_levels(KEY, {"41002": {1: 1}}, root=tmp_path)
    assert (read_record(KEY, tmp_path)["collected"], not_collected(KEY, tmp_path)) == (listed, known), "it stays in the file"
    mark(tmp_path, {})
    assert not_collected(KEY, tmp_path) == frozenset(), "what nobody knows any more does not count as known"


@pytest.mark.parametrize("marks", ["{", {"schema_version": 2, "marks": {}, "whole": {"crop": True}}, {"schema_version": 1, "marks": [], "whole": {"crop": True}},
                                   {"schema_version": 1, "marks": {"crop": "as a later version says it"}, "whole": {"crop": True}}])
def test_marks_that_do_not_read_rule_nothing_out(tmp_path, marks):
    write(account_file("marks", KEY, tmp_path), marks)
    assert read_marks(KEY, tmp_path) is not None and not_collected(KEY, tmp_path) == frozenset()


def test_a_list_that_does_not_read_rules_nothing_out(tmp_path):
    for listed in (None, "all", {"items": ["41002", "fish"], "categories": ["aquatic"]}, {"items": [41002], "categories": ["aquatic"]}, {"items": ["41002"]}):
        write(record_path(KEY, tmp_path), {"schema_version": 1, "cooking_level": None, "recipes": {}, "collected": listed, "updated_at": None})
        assert not_collected(KEY, tmp_path) == frozenset()
    write(record_path(KEY, tmp_path), "{")
    assert not_collected(KEY, tmp_path) == frozenset()
