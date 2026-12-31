"""The modules of the host that keep the records of an account lean one way, and each keeps its own.

Each has one thing (``obsyc-account/src/<thing>.rs``). When two lean on each other, whoever changes one has to know both. What
both need goes to a module below them, as ``materials.rs`` and ``reading.rs`` are. What only one needs lies in a folder of its name,
where the compiler keeps the others out (``backpack/``).

A record is written by the module of its name alone. Whoever needs something of it asks that module, as the neighbors ask the backpack
to take out what a gift uses: a second writer would have to know all that the first one looks after.

None says in an error or a log where a file is: the file of an account has its UID for a name, and the folders before it the name of the
computer's user. What kind of record it is, and what is wrong with it, is all that anybody needs.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "client/src-tauri/crates/obsyc-account/src"
STORAGE = ROOT / "client/src-tauri/crates/system/storage/src"


def leans(sources: dict[str, str]) -> dict[str, set[str]]:
    """For each module the others it uses, without its tests."""
    found: dict[str, set[str]] = {name: set() for name in sources}
    for name, source in sources.items():
        for path in re.findall(r"\b(?:super|crate)::(\w+|\{[^;]*\})", source.split("#[cfg(test)]")[0]):
            found[name] |= {word for word in re.findall(r"\w+", path) if word in sources and word != name}
    return found


def circles(uses: dict[str, set[str]]) -> list[str]:
    """The modules that come back to themselves."""
    def reached(name: str, seen: frozenset[str] = frozenset()) -> frozenset[str]:
        for other in uses[name] - seen:
            seen = reached(other, seen | {other})
        return seen

    return sorted(name for name in uses if name in reached(name))


def modules() -> dict[str, str]:
    """The source of each, without its tests."""
    sources: dict[str, str] = {}
    for path in SOURCES.rglob("*.rs"):
        name = path.relative_to(SOURCES).parts[0].removesuffix(".rs")
        if name != "lib":
            sources[name] = sources.get(name, "") + path.read_text(encoding="utf-8").split("#[cfg(test)]")[0]
    return sources


def strangers(sources: dict[str, str]) -> list[str]:
    """Who names the files of a record that has a module of its own."""
    records = re.findall(r"^    ([A-Z_]+): AccountFiles \{", sources["account_files"], re.MULTILINE)
    return [
        f"{name} opens the files of {record.lower()}"
        for name, source in sources.items() for record in records
        if name not in ("account_files", record.lower()) and re.search(rf"\b(?:{record}|{record.lower()}::FILES)\b", source)
    ]


def tells_where(source: str) -> list[str]:
    """What puts the path of a file into words, without the tests."""
    return re.findall(r"\w+(?:\(\))?\.display\(\)|\{\w*path\w*:\?\}|\{:\?\}[^;]*?\b\w*path\b", source.split("#[cfg(test)]\nmod tests")[0])


def test_no_two_modules_lean_on_each_other():
    sources = modules()
    assert len(sources) > 20 and circles(leans(sources)) == []


def test_a_record_is_kept_by_the_module_of_its_name():
    sources = modules()
    # The ingredients were in the file of the cooking record once, and are fetched from there
    assert strangers(sources) == ["backpack opens the files of cooking"]
    table = {"account_files": sources["account_files"]}
    assert strangers({**table, "cooking": "use super::backpack::{self, FILES};\nfn f() { backpack::FILES.save(locked, key, &file); }"}) == ["cooking opens the files of backpack"]
    assert strangers({**table, "beds": "use super::account_files::NEIGHBORS;"}) == ["beds opens the files of neighbors"]
    assert strangers({**table, "backpack": "use super::account_files::BACKPACK as FILES;", "cooking": "use super::backpack::bring_in_ingredients;"}) == []


def test_no_error_and_no_log_says_where_a_file_is():
    files = [path for folder in (SOURCES, STORAGE) for path in folder.rglob("*.rs")]
    assert len(files) > 25
    found = {path.relative_to(ROOT).as_posix(): tells_where(path.read_text(encoding="utf-8")) for path in files}
    assert {name: told for name, told in found.items() if told} == {}
    assert tells_where('log::warn!("cannot read {}: {err}", path.display());') == ["path.display()"]
    assert tells_where('format!("{backup_path:?}")') == ["{backup_path:?}"] and tells_where('log::warn!("{:?}: {err}", old_path);') != []
    assert tells_where('log::warn!("{error}");\n#[cfg(test)]\nmod tests { fn f() { panic!("{}", path.display()) } }') == []


def test_a_circle_is_found_also_by_way_of_a_third():
    assert circles(leans({"a": "use super::b::X;", "b": "use super::{c, a_name};", "c": "crate::a::f();", "d": "use super::a;"})) == ["a", "b", "c"]
    assert circles(leans({"a": "use super::b::X;", "b": "#[cfg(test)]\nmod tests { use crate::a; }"})) == []
