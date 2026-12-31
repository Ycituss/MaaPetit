"""What goes wrong with a file that is kept of an account is said without where the file is and whose it is: the path has the name of the
computer's user in it and the UID, and what a task says of an error gets into logs that players pass on, sometimes with the whole chain of
errors (``registration``, ``Evidence.save``). ``test_host_modules`` holds the host to the same."""

import ast
from collections.abc import Callable
import errno
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback
from types import SimpleNamespace

import pytest

from obsyc.agent import account_state, file_io, fishing_stats, harvest_stats, redeem_codes
from obsyc.agent.cooking import groups, record
from obsyc.agent.cooking.plans.l4.auto_cook import Account
from obsyc.agent.cooking.stove.l3.stove import Used
from obsyc.agent.file_io import RecordError
from obsyc.agent.orchard import Point, Tree, ledger as orchard
from obsyc.agent.shared import account_files, marks
from tests._fake_msvcrt import FakeMsvcrt
from tests.backpack_file import put_stock

AGENT = Path(__file__).parents[1] / "src" / "obsyc" / "agent"
UID = "100000001"
KEY = f"CN:{UID}"


def _session(upsert: Callable[..., bool], **more: object) -> Callable[[Path], object]:
    return lambda root: upsert(session_id="s", started_at="2026-12-30T10:00:00+08:00", day_key="2026-12-30", catches=1, account_key=KEY, root=root, **more)


def _reserve(root: Path) -> int:
    return orchard.Ledger(root / "config" / "orchard", UID, lambda: "2026-12-30").reserve_remaining(Tree("a", Point(1, 1), 1, 1), UID)


# What is kept of an account, by what a player calls it, and a change that is saved there
CHANGES: dict[str, Callable[[Path], object]] = {
    "料理记录": lambda root: record.mark_unlocked(KEY, ["地三鲜"], root=root),
    "背包记录": lambda root: record.merge_inventory_levels(KEY, {"41002": {1: 3}}, root=root),
    "账号状态": lambda root: redeem_codes.set_active_account_key(KEY, root=root),
    "钓鱼统计账本": _session(fishing_stats.upsert_fishing_session, mode="spot"),
    "收获统计账本": _session(harvest_stats.upsert_harvest_session, kind="shore"),
    "当日树位记录": _reserve,
}
READS: dict[str, tuple[Callable[[Path], Path], Callable[[Path], object]]] = {
    "料理记录": (lambda root: record.record_path(KEY, root), lambda root: record.read_record(KEY, root)),
    "背包记录": (lambda root: account_files.account_file("backpack", KEY, root), lambda root: record.read_record(KEY, root)),
    "食材组": (groups.groups_path, groups.read_ingredient_groups),
}


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "Users" / "somebody"
    monkeypatch.setattr(account_files, "_root", lambda root=None: home)
    monkeypatch.setattr(account_state, "STATE_PATH", home / "config" / "account_state.json")
    return home


def _refuse(monkeypatch, owner: object, name: str, code: int, *, only: str = "") -> None:
    """The file system refuses this call, and names the file, as it does."""
    real = getattr(owner, name)

    def refused(*args, **kwargs):
        path = str(kwargs.get("dir") or args[0])
        if not path.endswith(only):
            return real(*args, **kwargs)
        raise OSError(code, os.strerror(code), str(Path(path) / f"{UID}.json"))

    monkeypatch.setattr(owner, name, refused)


def _held(monkeypatch) -> None:
    monkeypatch.setattr(file_io, "_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", FakeMsvcrt(held=True))


FAULTS: dict[str, tuple[Callable[[pytest.MonkeyPatch], None], str]] = {
    "no temporary file": (lambda patch: _refuse(patch, tempfile, "mkstemp", errno.EACCES), "访问被拒绝。"),
    "a full disk": (lambda patch: _refuse(patch, tempfile, "mkstemp", errno.ENOSPC), "磁盘空间不足。"),
    "not replaced": (lambda patch: _refuse(patch, Path, "replace", errno.EACCES), "访问被拒绝。"),
    "no lock file": (lambda patch: _refuse(patch, Path, "open", errno.EROFS, only=".lock"), f"系统错误 {errno.EROFS}。"),
    "somebody has the lock": (_held, "被别的程序占用，等了约 10 秒仍未释放。"),
}


def _says_nothing_of_where(text: str, root: Path) -> None:
    assert [private for private in (str(root), root.name, root.as_posix(), UID, ".json", ".tmp", ".lock") if private in text] == []


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("label", CHANGES)
def test_what_could_not_be_saved_is_named_and_not_where_it_is(label, fault, root, monkeypatch):
    refuse, why = FAULTS[fault]
    before = _files(root)
    with monkeypatch.context() as patch:
        refuse(patch)
        with pytest.raises(RecordError) as raised:
            CHANGES[label](root)
    # The lock of the kitchen is taken before anybody knows which of its records changes
    said = "料理记录" if label == "背包记录" and "lock" in fault else label
    assert str(raised.value) == f"无法保存{said}：{why}"
    _says_nothing_of_where(_as_it_is_kept(raised.value), root)
    assert _files(root) == before
    CHANGES[label](root)
    assert _files(root) != before


def _files(root: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in root.rglob("*") if path.is_file() and path.suffix != ".lock"}


def _as_it_is_kept(error: BaseException) -> str:
    """With all the errors it came from, but without the lines of the program they went through."""
    return "".join(line for line in traceback.format_exception(error) if not line.startswith("  File "))


@pytest.mark.parametrize("label", READS)
def test_what_could_not_be_read_is_named_and_not_where_it_is(label, root, monkeypatch):
    where, read = READS[label]
    path = where(root)
    path.parent.mkdir(parents=True)
    for content in (b"{", b"\xff\xfe\x00", None):
        if content is None:
            path.write_text("{}", encoding="utf-8")
            _refuse(monkeypatch, Path, "read_text", errno.EACCES, only=str(path))
        else:
            path.write_bytes(content)
        with pytest.raises(RecordError) as raised:
            read(root)
        assert str(raised.value) == f"无法读取{label}：{'JSON 格式无效' if content else '访问被拒绝'}。"
        _says_nothing_of_where(_as_it_is_kept(raised.value), root)


def test_marks_and_the_state_that_cannot_be_read_stop_nobody(root, monkeypatch):
    path = account_files.account_file("marks", KEY)
    path.parent.mkdir(parents=True)
    assert marks.read_marks(KEY) is None
    path.write_text("null", encoding="utf-8")
    assert marks.read_marks(KEY) == marks.Marks({}, {})
    _refuse(monkeypatch, Path, "read_text", errno.EACCES)
    assert marks.read_marks(KEY) == marks.Marks({}, {})
    _refuse(monkeypatch, Path, "stat", errno.EACCES)
    assert account_state.load_account_state(root) == {"current_uid": None, "accounts": {}}
    assert account_files.is_recorded("cuisine", KEY) is False


@pytest.mark.parametrize("fault", FAULTS)
def test_the_log_of_a_cook_says_what_was_not_saved_and_the_cook_goes_on(fault, root, monkeypatch):
    put_stock(KEY, {"41002": [9]})
    account, log = Account(SimpleNamespace(account_key=lambda: KEY)), []  # type: ignore[arg-type]
    refuse, why = FAULTS[fault]
    refuse(monkeypatch)
    assert account.consume([Used("草鱼", 0, 1, 2)], log.append) == []
    said = "料理记录" if "lock" in fault else "背包记录"
    assert log == [f"用掉的食材没能记进库存记录：无法保存{said}：{why}"]


def test_what_was_saved_counts_although_its_lock_does_not_open(root, monkeypatch):
    """Else it would come off once more with the next."""
    class Stuck(FakeMsvcrt):
        def locking(self, fd, mode, nbytes):
            if mode == self.LK_UNLCK:
                raise OSError(errno.EACCES, os.strerror(errno.EACCES))

    put_stock(KEY, {"41002": [9]})
    account, log = Account(SimpleNamespace(account_key=lambda: KEY)), []  # type: ignore[arg-type]
    monkeypatch.setattr(file_io, "_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", Stuck())
    for units, left in ((2, 7), (1, 6)):
        assert account.consume([Used("草鱼", 0, 1, units)], log.append) == ["草鱼"]
        assert record.read_inventory(KEY, root).levels("41002")[0].count == left
    assert log == []


# ── whoever writes something new ──────────────────────────────────────────────
BOUNDARY = "file_io.py"
# They say where something is that is kept of an account
WHERE = {"account_file", "record_path", "backpack_path", "groups_path", "ledger_path", "stats_path", "harvest_stats_path", "account_state_path"}
# Whoever is behind one of these is not heard outside of it but by a ``RecordError``
LOCKS = {"locked_files", "_store_lock", "locked_store", "account_state_lock", "ledger_lock"}
OPENS = {"read_text", "read_bytes", "write_text", "write_bytes", "open", "write_json", "unlink", "replace", "rename", "copy", "copyfile", "move"}
FILE_ERRORS = {"OSError", "IOError", "EnvironmentError", "PermissionError", "FileNotFoundError"}


def _name(node: ast.AST) -> str:
    return ast.unparse(node.func if isinstance(node, ast.Call) else node).split(".")[-1]


def tells_where(source: str) -> list[str]:
    """The lines where an error with the path of such a file gets out."""
    tree, found = ast.parse(source), set()
    asked = {_name(node) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    if not asked & (WHERE | LOCKS):
        return []

    def look(node: ast.AST, named: frozenset[str], behind: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            named, behind = frozenset(), node.name.endswith("_locked")  # its caller has the lock
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            named |= {ast.unparse(target) for one in ast.walk(node) if isinstance(one, ast.Assign) and is_where(one.value, named) for target in one.targets}
        if isinstance(node, ast.With):
            behind |= any(_name(item.context_expr) in LOCKS for item in node.items)
        if isinstance(node, ast.Call) and not behind and _name(node) in OPENS:
            if any(is_where(one, named) for one in ([node.func.value] if isinstance(node.func, ast.Attribute) else []) + node.args):
                found.add(f"{node.lineno}: {ast.unparse(node)}")
        if isinstance(node, ast.ExceptHandler) and node.name and node.type and FILE_ERRORS & {_name(one) for one in ast.walk(node.type) if isinstance(one, (ast.Name, ast.Attribute))}:
            for one in ast.walk(node):
                told = one.value if isinstance(one, ast.FormattedValue) else one.args[0] if isinstance(one, ast.Call) and _name(one) in ("str", "repr") and one.args else \
                    one.cause if isinstance(one, ast.Raise) else None
                if isinstance(told, ast.Name) and told.id == node.name:
                    found.add(f"{getattr(one, 'lineno', node.lineno)}: {node.name} of {ast.unparse(node.type)}")
        for child in ast.iter_child_nodes(node):
            look(child, named, behind)

    def is_where(node: ast.AST, named: frozenset[str]) -> bool:
        if isinstance(node, ast.Call):
            return _name(node) in WHERE or isinstance(node.func, ast.Attribute) and is_where(node.func.value, named)
        return ast.unparse(node) in named or isinstance(node, ast.Attribute) and is_where(node.value, named)

    look(tree, frozenset(), False)
    return sorted(found)


def test_nobody_says_where_the_file_of_an_account_is():
    sources = {path.relative_to(AGENT).as_posix(): path.read_text(encoding="utf-8") for path in AGENT.rglob("*.py")}
    assert {file: told for file, source in sources.items() if file != BOUNDARY and (told := tells_where(source))} == {}
    lock = re.compile(r"import .*\bprocess_file_lock\b|\bprocess_file_lock\(")
    assert {file for file, source in sources.items() if lock.search(source)} == {BOUNDARY}, "take a lock with locked_store()"


@pytest.mark.parametrize("source, told", [
    ("json.loads(account_file('marks', key).read_text())", True), ("path = stats_path(root, key)\nwrite_json(path, doc)", True),
    ("def save(root):\n    path = account_state_path(root)\n    with path.open('w') as file:\n        file.write('')", True),
    ("os.replace(temporary, record_path(key).with_suffix('.json'))", True),
    ("try:\n    with ledger_lock(base):\n        f()\nexcept OSError as error:\n    log(f'not saved: {error}')", True),
    ("try:\n    account_file('marks', key)\nexcept (ValueError, PermissionError) as error:\n    raise Lost('gone') from error", True),
    ("def save(root):\n    with ledger_lock(base):\n        path = stats_path(root, key)\n        write_json(path, doc)", False),
    ("def _merge_locked(root):\n    write_json(stats_path(root, key), doc)", False), ("read_stored(record_path(key), '料理记录', None)", False),
    ("account_file('marks', key)\nwrite_json(report, {})", False), ("write_json(picture, {})\ntry:\n    f()\nexcept OSError as error:\n    log(error)", False),
    ("try:\n    with ledger_lock(base):\n        f()\nexcept RecordError as error:\n    log(f'not saved: {error}')", False),
])
def test_an_error_that_would_say_it_is_seen(source, told):
    assert bool(tells_where(source)) is told
