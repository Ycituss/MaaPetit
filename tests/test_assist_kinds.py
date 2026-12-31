"""The kinds of help of the resident assist stand each by itself, and nothing is forgotten that belongs to one.

What each of them does is told in ``test_assist_stories.py``. A rule is worth something only when it sees a mistake: each is
shown some here, and beside them something honest that has to pass.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import cache
import inspect
import json
from pathlib import Path
import re
from typing import NamedTuple

import pytest

from obsyc.agent.action.assist.hands import Hands
from obsyc.agent.action.assist.help import Gap, Help, Look
from obsyc.agent.action.assist.kinds import KINDS
from obsyc.agent.action.assist.kinds.dialogue import Dialogue
from obsyc.agent.action.assist.kinds.eating import Eating
from obsyc.agent.action.assist.kinds.jump import Jump
from obsyc.agent.action.assist.kinds.rhythm import Rhythm
from obsyc.agent.action.assist.kinds.tools import Tongs
from tests.assist_stories import WORLD, Claim, Played, Screen, play, says, stand_ins
from tests.assist_stories.chance import SWITCHES, story
from tests.assist_stories.game import play_story, playing
from tests.test_assist_stories import ALBUM, FOOTPRINTS, PACE, SAID
from tests.test_i18n_integrity import _client_locale_values

ROOT = Path(__file__).resolve().parents[1]
ASSIST = ROOT / "src/obsyc/agent/action/assist"
PACKAGE = "obsyc.agent.action.assist"
SWITCH = "Obsyc_Assist_"
LANGUAGES = ("zh-CN", "en-US", "zh-TW", "ja-JP", "ko-KR")  # the community keeps the others: they may lag behind, and show English then


# ── each by itself ──────────────────────────────────────────────────────
def imported(source: str, package: str) -> Iterator[str]:
    """All that a file of this package imports, by its full name."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
            yield from (".".join([*above, *([node.module] if node.module else []), alias.name]) for alias in node.names)


def knows_a_kind(source: str, own: str = "", package: str = PACKAGE) -> list[str]:
    """What a file takes from the kinds of help, besides its own. ``assist.helps`` leads to all of them."""
    names = {name.removeprefix(f"{PACKAGE}.kinds.").split(".")[0] for name in imported(source, package) if name.startswith(f"{PACKAGE}.kinds.")}
    return sorted(names - {own}) + [found for found in re.findall(r"assist\.helps\b", source) if own]


KIND_FILES = sorted(path.stem for path in (ASSIST / "kinds").glob("*.py") if path.stem != "__init__")
OTHER_FILES = sorted(path.stem for path in ASSIST.glob("*.py"))


@pytest.mark.parametrize("name", KIND_FILES)
def test_no_kind_of_help_uses_another(name):
    """What two of them need goes into a file beside ``loop.py``. What one has to tell the others is in ``facts.py``."""
    assert knows_a_kind((ASSIST / f"kinds/{name}.py").read_text(encoding="utf-8"), own=name, package=f"{PACKAGE}.kinds") == []


@pytest.mark.parametrize("name", OTHER_FILES)
def test_the_loop_and_all_beside_it_know_none_of_them(name):
    assert knows_a_kind((ASSIST / f"{name}.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("source, found", [
    ("from obsyc.agent.action.assist.kinds.dialogue import text_of", ["dialogue"]),
    ("from obsyc.agent.action.assist.kinds import dialogue", ["dialogue"]),
    ("def f():\n    from .dialogue import text_of", ["dialogue"]),
    ("from ..kinds.eating import Eating", ["eating"]),
    ("import obsyc.agent.action.assist.kinds.eating as eating", ["eating"]),
    ("def look(self, seen):\n    return self.assist.helps[0].jumped", ["assist.helps"]),
    ("from obsyc.agent.action.assist.help import Help\nfrom ..bubble_text import read_bubble", []),
    ("def look(self, seen):\n    return self.assist.talk.hides(seen)", []),
])
def test_who_uses_another_one_is_found(source, found):
    assert knows_a_kind(source, own="jump", package=f"{PACKAGE}.kinds") == found


# ── a guest in the game ─────────────────────────────────────────────────
# The ways that ``Hands`` has itself, and what it has from ``Runtime`` that neither waits for the game nor goes into it. The rest
# is how a task looks and acts: until the game is in front again it waits, and with one kind of help so would all the others.
A_GUEST_MAY = {
    *vars(Hands), "fishing_vision",
    "log", "ocr", "find_text", "game_keys", "stopped", "controller", "display_profile", "capture_vertical_scale", "capture_horizontal_scale",
}


def as_a_task_does(source: str) -> list[str]:
    def is_hands(node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id == "hands" or isinstance(node, ast.Attribute) and node.attr == "hands"

    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and is_hands(node.value) and node.attr not in A_GUEST_MAY:
            found.append(node.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and is_hands(node.func.value):
            if node.func.attr in ("ocr", "find_text") and "frame" not in {keyword.arg for keyword in node.keywords}:
                found.append(f"{node.func.attr} takes a picture itself")
    return sorted(found)


@pytest.mark.parametrize("name", KIND_FILES)
def test_a_kind_of_help_never_waits_for_the_game(name):
    """What it needs beyond the ways in ``hands.py`` becomes one more there."""
    assert as_a_task_does((ASSIST / f"kinds/{name}.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("source, found", [
    ("hands.click(640, 360, post_delay=0.0)", ["click"]),
    ("frame = self.hands.capture()", ["capture"]),
    ("hands.press_key('F')\nhands.sleep(0.5)", ["press_key", "sleep"]),
    ("self.assist.hands.ocr(roi=ROI)", ["ocr takes a picture itself"]),
    ("hands.tap(key)\nhands.click_at((640, 360), True)\nhands.ocr(roi=ROI, frame=seen.frame)\nself.card.poll(seen.frame, seen.at, hands.ocr)", []),
])
def test_who_waits_for_the_game_is_found(source, found):
    assert as_a_task_does(source) == found


# ── who asks comes after who answers ────────────────────────────────────
ANSWERS = {"talk": Dialogue, "strength": Eating}


def asks(kind: type[Help]) -> set[str]:
    """The loop asks whether a dialogue is open for everybody with a ``hush``. For the rest it is in his file."""
    source = Path(inspect.getfile(kind)).read_text(encoding="utf-8")
    return {fact for fact in ANSWERS if re.search(rf"\bassist\.{fact}\b", source)} | ({"talk"} if kind.hush is not None else set())


def asks_too_early(order: Sequence[type[Help]]) -> list[str]:
    """On his picture nobody has said anything about it yet, so he hears about the picture before."""
    return [f"{kind.__name__} asks assist.{fact} before {ANSWERS[fact].__name__} has looked" for place, kind in enumerate(order)
            for fact in sorted(asks(kind)) if kind is not ANSWERS[fact] and ANSWERS[fact] in order[place:]]


def test_whoever_asks_stands_after_whoever_answers():
    assert asks_too_early(KINDS) == []


@pytest.mark.parametrize("order, found", [
    ((Jump, Dialogue), ["Jump asks assist.talk before Dialogue has looked"]),
    ((Dialogue, Tongs, Eating), ["Tongs asks assist.strength before Eating has looked"]),
    ((Eating, Dialogue), ["Eating asks assist.talk before Dialogue has looked"]),
    ((Rhythm, Dialogue, Eating, Tongs, Jump), []),
])
def test_who_asks_too_early_is_found(order, found):
    assert asks_too_early(order) == found


# ── what belongs to one ─────────────────────────────────────────────────
class Places(NamedTuple):
    """Where one more of them has to be written down, besides its own file."""

    nodes: Mapping[str, dict]               # resource/pipeline/exploration.json
    options: Mapping[str, dict]             # tasks/Exploration.json
    client: Mapping[str, str]               # the card, by the file
    stories: Mapping[str, Collection[str]]
    texts: Mapping[str, Mapping[str, str]]  # what is written on the card, by the language
    pages: Mapping[str, str]                # the options in the docs


@cache
def everywhere() -> Places:
    return Places(
        json.loads((ROOT / "resource/pipeline/exploration.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "tasks/Exploration.json").read_text(encoding="utf-8"))["option"],
        {file.name: file.read_text(encoding="utf-8")
         for file in (ROOT / "client/src/types/exploration.ts", ROOT / "client/src/features/assist/ResidentAssistModal.tsx")},
        {"SAID in tests/test_assist_stories.py": set(SAID), "PACE in tests/test_assist_stories.py": set(PACE),
         "SWITCHES in tests/assist_stories/chance.py": set(SWITCHES)},
        {language: _client_locale_values(language) for language in LANGUAGES},
        {page: (ROOT / page).read_text(encoding="utf-8") for page in ("docs/zh-cn/protocol/interface-schema.md", "docs/en-us/protocol/interface-schema.md")},
    )


def forgotten(kind: type[Help], places: Places) -> list[str]:
    short, start = kind.switch.removeprefix(SWITCH), "Yes" if kind.by_default else "No"
    option, node = f"Assist{short}", places.nodes.get(kind.switch, {}).get("custom_action_param", {})
    written = places.options.get(option, {})
    sets = {case["name"]: case["pipeline_override"].get(kind.switch, {}).get("custom_action_param", {}).get("value") for case in written.get("cases", [])}
    asked = {
        **{f"{kind.__name__} has no {method}": True for method in sorted(kind.__abstractmethods__)},
        f"resource/pipeline/exploration.json has no {kind.switch} that is {kind.by_default}": node.get("value") is not kind.by_default,
        f"tasks/Exploration.json has no {option} that turns it on and off": sets != {"Yes": True, "No": False},
        f"{option} does not start with {start}": written.get("default_case") != start,
        **{f"{file} has no {option}": f"key: '{option}'" not in text for file, text in places.client.items()},
        **{f"client/src/i18n/locales/{language}.ts has no {text}": text not in texts for language, texts in places.texts.items()
           for text in (f"residentAssist.features.{option}.label", f"residentAssist.features.{option}.hint")},
        **{f"{page} has no row for {option}": f"\n| `{option}` |" not in text for page, text in places.pages.items()},
        **{f"{table} says nothing of {short}": short not in told for table, told in places.stories.items()},
    }
    return [what for what, is_missing in asked.items() if is_missing]


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.__name__)
def test_every_kind_of_help_is_written_down_wherever_it_has_to_be(kind):
    assert forgotten(kind, everywhere()) == []


class Digging(Jump):
    name, switch, counts = "digging", "Obsyc_Assist_Digging", ("digging",)


class Idle(Help):
    name, switch, front, cooldown = "idle", "Obsyc_Assist_AutoJump", 1.0, 1.0


def test_what_was_forgotten_is_found():
    assert forgotten(Idle, everywhere()) == ["Idle has no look"]
    without = everywhere()
    set_to = {name: {"custom_action_param": {"value": name == "Yes"}} for name in ("Yes", "No")}
    option = {"default_case": "No", "cases": [{"name": name, "pipeline_override": {Digging.switch: value}} for name, value in set_to.items()]}
    everything = Places(
        {**without.nodes, Digging.switch: set_to["No"]}, {**without.options, "AssistDigging": option},
        {file: f"{text}\nkey: 'AssistDigging'" for file, text in without.client.items()},
        {table: {*told, "Digging"} for table, told in without.stories.items()},
        {language: {**texts, **{f"residentAssist.features.AssistDigging.{part}": "..." for part in ("label", "hint")}} for language, texts in without.texts.items()},
        {page: f"{text}\n| `AssistDigging` |" for page, text in without.pages.items()},
    )
    assert forgotten(Digging, everything) == []
    left_out = {place: forgotten(Digging, everything._replace(**{place: getattr(without, place)})) for place in Places._fields}
    assert {place: len(missing) for place, missing in left_out.items()} == {"nodes": 1, "options": 2, "client": 2, "stories": 3, "texts": 10, "pages": 2}
    on_from_the_start = {**everything.options, "AssistDigging": {**option, "default_case": "Yes"}}
    assert forgotten(Digging, everything._replace(options=on_from_the_start)) == ["AssistDigging does not start with No"]


# ── the table beside the list ───────────────────────────────────────────
def table_of(text: str) -> list[tuple[str, float, float | None, float]]:
    rows = re.findall(r"^([A-Z]\w+) {2,}\S.*? {2,}([\d.]+) +([\d.]+|-) +([\d.]+)(?: {2,}.*)?$", text, re.MULTILINE)
    return [(name, float(front), None if behind == "-" else float(behind), float(after)) for name, front, behind, after in rows]


def as_they_are(kinds: Sequence[type[Help]]) -> list[tuple[str, float, float | None, float]]:
    return [(kind.__name__, kind.front, kind.behind, kind.AFTER_LINE if kind is Dialogue else kind.cooldown) for kind in kinds]


def test_the_table_says_what_they_do():
    from obsyc.agent.action.assist import kinds

    assert table_of(kinds.__doc__ or "") == as_they_are(KINDS)


def test_a_line_that_is_missing_or_wrong_is_found():
    honest = "Jump   jumps over what is in the way   0.1   -   0.55\nRhythm   plays a song   0.1   0.4   2   and more"
    assert table_of(honest) == as_they_are((Jump, Rhythm))
    assert table_of(honest.replace("0.55", "0.6")) != as_they_are((Jump, Rhythm)) != table_of(honest.split("\n")[0])


# ── one that is busy for a while ────────────────────────────────────────
class Behind(Help):
    """Made up, and put behind all others: it wants to see every picture."""

    name, switch, front, behind, cooldown = "behind", f"{SWITCH}Behind", 0.1, 0.1, 0.1
    hush, sees_all, said = None, True, "one behind all others"

    def look(self, seen):
        playing().on(seen.frame, "behind")
        return Look.NOTHING


class Tidying(Help):
    """Made up as well: busy for three seconds when the map is open."""

    name, switch, front, cooldown = "tidying", f"{SWITCH}Tidying", 0.5, 9.0
    hush, said = None, "tidying the map"

    def look(self, seen):
        if playing().on(seen.frame, "map").covered != "map":
            return Look.NOTHING
        self.hands.pause(3.0)
        return Look.TOOK_OVER


class Silent(Tidying):
    """The same, but it does not say so."""

    def look(self, seen):
        return Look.ACTED if super().look(seen) is Look.TOOK_OVER else Look.NOTHING


@pytest.fixture
def with_kinds(monkeypatch):
    with stand_ins():
        yield lambda *kinds: monkeypatch.setattr("obsyc.agent.action.exploration.KINDS", kinds)


def too_late(played: Played) -> list[str]:
    """Who looked at a picture from before somebody was busy. A click on it hits where something was."""
    return [note.what for note in played.notes if note.kind == "too late"]


@pytest.mark.parametrize("kind, shows, got", [
    ("Rhythm", Screen(song="LISTEN"), 1), ("Fishing", Screen(bite=True), 1),
    ("Footprints", FOOTPRINTS, 2), ("Footprints", FOOTPRINTS, 0), ("Encyclopedia", ALBUM, 2), ("Encyclopedia", ALBUM, 0),
], ids=["a song", "a reel", "footprints", "footprints in vain", "the album", "the album in vain"])
def test_nobody_behind_a_busy_one_gets_to_see_the_old_picture(kind, shows, got, with_kinds):
    """Nobody is behind the album yet, but the next kind may come there."""
    with_kinds(*KINDS, Behind)
    played = play(f"{kind} Behind", {0: shows, 0.5: Screen()}, until=12, claim=Claim(got=got))
    assert len(played.sent) == 1 and played.asked["behind"] and too_late(played) == []


def test_whoever_is_busy_and_does_not_say_so_is_found(with_kinds):
    """In stories by chance with all others on, and so with the next kind as well."""
    on = frozenset({*SWITCHES, "Tidying", "Behind"} - {"Rhythm", "Fishing", "Footprints", "Encyclopedia"})

    def found(*more: type[Help]) -> list[str]:
        with_kinds(*more, *KINDS, Behind)
        return [what for number in (1, 2, 4, 5) for what in too_late(play_story(replace(story(number), on=on)))]

    assert found() == [] and found(Tidying) == [] and found(Silent)


@pytest.mark.parametrize("leaves, sent", [(None, ["0.00 F"]), (Gap.BUSY, ["0.00 F"]), (Gap.ANEW, ["0.00 F", "3.60 F"])])
def test_the_next_one_that_is_busy_is_a_file_and_its_lines_too(leaves, sent, with_kinds, monkeypatch):
    """What it says of itself is enough for the loop and for those who remember something: here for the dialogue, which does not go
    on twice from the same line, unless nothing from before counts any more. The others look again at their next turn."""
    monkeypatch.setattr(Tidying, "leaves", leaves)
    with_kinds(Tidying, *KINDS)
    line, prompt = says("typing"), WORLD.but(prompt="拾取")
    assert play("Tidying Dialogue", {0: line, 0.5: line.but(covered="map"), 1: line}, until=4).sent == sent
    assert play("Tidying Pickup", {0: WORLD, 0.9: prompt.but(covered="map"), 1.1: prompt}, until=4.3).sent == ["4.20 F"]


# ── what only one of them may have ──────────────────────────────────────
def doubled(kinds: Sequence[type[Help]]) -> list[str]:
    """One that began as a copy of another and still has its name, its switch or its number in the statistics."""
    names, switches, counts = [kind.name for kind in kinds], [kind.switch for kind in kinds], [count for kind in kinds for count in kind.counts]
    return sorted({said for each in (names, switches, counts) for said in each if each.count(said) > 1})


class Copied(Jump):
    pass


def test_names_and_counts_are_each_one_s_own():
    assert doubled(KINDS) == [] and doubled((Jump, Digging)) == []
    assert doubled((Jump, Copied)) == ["Obsyc_Assist_AutoJump", "auto_jump", "jumps"]
