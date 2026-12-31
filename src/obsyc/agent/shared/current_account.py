"""Whose records a task works on, whether the game shows it or not.

The client keeps records of every account (``account_files``), and knows which
account is current. The answers here follow its own (``shown_key`` and ``certain_key`` in
``obsyc-account/src/account_files.rs``), so that both sides open the same record; the tests of both read the
same cases (``tests/fixtures/account_choice.json``). The UID in a corner of the game is read by
``stats_accounts.detect_account_key``.

This is a side service: it never touches the game, and any feature can use it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from obsyc.agent.file_io import read_json
from obsyc.agent.shared.account_files import REGION, config_dir, is_recorded, recorded_uids

# The records that make an account known when there is one of it: those the cooking record and the
# backpack are opened for, and all. And with those that only say that the account is there as well.
COOKING = ("accounts", "cuisine", "backpack")
RECORDS = (*COOKING, "marks", "neighbors")
ANY_RECORD = (*RECORDS, "wishlist")
UID_LOOKS = 5


def _account_key(value: object) -> str | None:
    """``CN:<uid>`` for a valid key or bare UID, else None. (``stats_accounts.normalize_account_key``
    names the ledger of a statistic instead: anything else goes to ``default``.)"""
    raw = str(value or "").strip()
    uid = raw.removeprefix(f"{REGION}:")
    if 6 <= len(uid) <= 32 and uid.isascii() and uid.isdigit():
        return f"{REGION}:{uid}"
    return None


def active_account_key(root: Path | None = None) -> str | None:
    """The account the client treats as current; None when it has none."""
    config = config_dir(root)
    index = read_json(config / "accounts" / "index.json", default=None)
    if isinstance(index, dict):
        key = _account_key(index.get("active_game_account"))
        if key:
            return key
    state = read_json(config / "account_state.json", default=None)
    if isinstance(state, dict):
        return _account_key(state.get("current_uid"))
    return None


def _accounts_in(root: Path | None, records: Iterable[str]) -> set[str]:
    return {key for kind in records for uid in recorded_uids(kind, root) if (key := _account_key(uid))}


def default_account_key(root: Path | None = None) -> str:
    """The account the client opens the cooking record and the backpack for: the active one, else the first with
    such a record.

    An account that only other records know comes after a default record: no account takes that over, so it
    would seem gone."""
    if key := active_account_key(root) or min(_accounts_in(root, COOKING), default=None):
        return key
    if any(is_recorded(kind, "default", root) for kind in ("cuisine", "backpack")):
        return "default"
    return min(_accounts_in(root, RECORDS), default="default")


def certain_account_key(root: Path | None = None) -> str | None:
    """The account the player uses: the active one or the only one known, ``default`` before any is known.
    None when that would be a guess: no account is active and several are known."""
    active, known = active_account_key(root), _accounts_in(root, RECORDS)
    if active is None and len(known) > 1:
        return None
    return active or min(known, default="default")


def several_accounts(root: Path | None = None) -> bool:
    """Whether the game may be another account's than the one the client treats as current: there are several. The host saves no scan
    then that has read no UID (``Found::may_go_in`` in ``obsyc-account/src/reading.rs``)."""
    active = active_account_key(root)
    return len(_accounts_in(root, ANY_RECORD) | ({active} if active else set())) > 1


@dataclass(frozen=True)
class GameAccount:
    """Whose game it is, as far as that can be told."""

    key: str | None  # None when it would be a guess
    shown: bool  # the game says so; else it is the account the client treats as current


def game_account(read_uid: Callable[[], str | None], looks: int = UID_LOOKS) -> GameAccount:
    """The account whose UID the game shows or, when it shows none, the one the client treats as current.
    ``read_uid`` looks once, at a new picture.

    A UID that is not the current account's has to read the same twice: one digit read wrong must not start
    a record of its own. When it does not, somebody else may be logged in, and nobody can say who."""
    current = certain_account_key()
    seen: set[str] = set()
    for _ in range(looks):
        shown = read_uid()
        if shown is None:
            continue
        if shown == current or shown in seen:
            return GameAccount(shown, shown=True)
        seen.add(shown)
    return GameAccount(None if seen else current, shown=False)


def _one_digit_off(key: str, other: str) -> bool:
    return len(key) == len(other) and sum(one != another for one, another in zip(key, other)) == 1


# What a task does when the UID does not read. It says one of these where it finds out whose game it is (``RunAccount``):
# - ``refuse``: it goes by the account that the player certainly uses, and does not begin when that would be a guess. What it
#   finds goes into a record, and must not go into somebody else's.
# - ``nobody``: the same, but when it would be a guess it goes on, and is nobody's.
# - ``opened``: it goes by the record that the client opens for cooking, whoever plays (``default_account_key``).
type Unread = Literal["refuse", "nobody", "opened"]


class AccountUnknown(RuntimeError):
    """Nobody can say whose game it is, and the task does not go on without that."""


class RunAccount:
    """The one account that a run is about, from its first look at the game to its last record. All that a run knows of an
    account, and all that it writes, goes by ``now``.

    It begins with the account whose UID the game shows. When none reads, that is only assumed, and the game may turn out to
    be another's later on (``look_again``). What was seen in the game until then was theirs all along. What was decided by
    the record of the first one does not hold for them: nothing done yet, begin again; else stop, and say so."""

    def __init__(self, read_uid: Callable[[], str | None], *, unread: Unread, looks: int = UID_LOOKS):
        """``read_uid`` looks once, at a new picture. Raises ``AccountUnknown`` when the task refuses to go on without knowing."""
        self._read_uid = read_uid
        self.went_by_record = False  # what was read or done until now was decided by what the record of this account says
        self.confirmed = False  # a later look, at another page, has shown the very account that it was taken for until then
        self.now = game_account(read_uid, looks)
        if unread == "opened" and not self.now.shown:
            self.now = GameAccount(default_account_key(), shown=False)
        if unread == "refuse" and self.now.key is None:
            raise AccountUnknown("不知道现在登录的是哪个账号：没有读清游戏右下角的 UID。请回到主界面，让 UID 露出来，再扫描一次。")

    @property
    def key(self) -> str:
        """Whose records to open. There is one always, but for a task that goes on for ``nobody``."""
        if self.now.key is None:
            raise LookupError("nobody can say whose game this is")
        return self.now.key

    @property
    def as_expected(self) -> bool:
        """The game shows the very account that the client treats as current. One look is enough to say so: a digit read wrong
        would have made another one of it."""
        return self.now.shown and self.now.key == certain_account_key()

    @property
    def may_go_in(self) -> bool:
        """What the run did in this game may go into the record of ``now``: the game has shown whose it is, or nobody else is known here
        whose it could be. What went into the wrong record stays there. The host takes in a scan by the same rule
        (``Found::may_go_in`` in ``obsyc-account/src/reading.rs``)."""
        return self.now.shown or self.now.key is not None and not several_accounts()

    def look_again(self) -> GameAccount | None:
        """Look once more. When the game turns out to be another account's, it is ``now`` theirs, and this says what it was
        taken for before; else None. One digit read wrong is no other account: that one has to read the same twice. A page
        that stands still reads wrong twice as well, so one digit off counts only for an account that is known here."""
        shown = self._read_uid()
        if shown is None:
            return None
        if shown == self.now.key:
            self.now, self.confirmed = GameAccount(shown, shown=True), True
            return None
        if self.now.key is not None and _one_digit_off(shown, self.now.key) and shown not in {certain_account_key(), *_accounts_in(None, RECORDS)}:
            return None
        if self._read_uid() != shown:
            return None
        before, self.now, self.confirmed = self.now, GameAccount(shown, shown=True), False
        return before

    def was_another(self) -> bool:
        """Look once more, after something was read. True when that is not of the account that it is ``now``: the game showed another
        one before, or was taken for one whose record had a say in what was read."""
        before, by_record = self.look_again(), self.went_by_record
        self.went_by_record = by_record and before is None
        return before is not None and (before.shown or by_record)
