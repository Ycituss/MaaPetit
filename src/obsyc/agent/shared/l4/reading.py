"""What a task has read in the game for an account, as its report has it (``layers.l4.task_report`` for the rest of a report):
whose it is, and whether the game said so. The host takes it in (``obsyc-account/src/reading.rs``), and the client has it under
the same name (``records/reading``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_report import TaskReport
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.account_files import now
from obsyc.agent.shared.current_account import UID_LOOKS, RunAccount, Unread, several_accounts
from obsyc.agent.task_control import TaskStopped


def run_account(task: Task, label: str, *, unread: Unread, looks: int = UID_LOOKS) -> RunAccount:
    """The account that this run is about (``RunAccount``). A stop while it looks for the UID says which task it was: ``label``."""
    def shown() -> str | None:
        if task.stopped:
            raise TaskStopped(f"{label}已停止。")
        return task.account_key()

    return RunAccount(shown, unread=unread, looks=looks)


class AccountReport(TaskReport):
    """A report of what belongs to one account: ``account``, and ``account_certain``, whether the game showed
    whose it is (``certain``). Without a UID it is the account the client treats as current, and the client may compare what
    was read with what it has of that account. ``started_at`` is when it began: what the player changed by hand since
    then is newer than what was read."""

    def __init__(self, label: str, session: str, path: Path):
        super().__init__(label, session, path)
        self.account: str | None = None
        self.account_certain = False
        self.started_at = now()
        self._whose: RunAccount | None = None

    def found(self) -> dict[str, Any]:
        return {"account": self.account, "account_certain": self.account_certain, "started_at": self.started_at}

    def settle_account(self, task: Task, *, unread: Unread) -> RunAccount:
        """See whose game this is, before the scan starts: what it finds goes there, whatever the client has
        open when it is saved. ``unread``: what this scan does when the UID does not read."""
        self._whose = whose = run_account(task, self.label, unread=unread)
        self.account, self.account_certain = whose.now.key, self.certain(whose)
        if not whose.now.shown:
            self.note(f"没有读{'清' if whose.now.key is None else '到'}游戏右下角的 UID，{self.without_uid()}")
        return whose

    def without_uid(self) -> str:
        """What becomes of the finds when no UID is read until the end."""
        return "结果会存到客户端当前的账号。"

    def certain(self, whose: RunAccount) -> bool:
        """What it takes for ``account_certain``: the game has shown the UID."""
        return whose.now.shown

    def look_again(self) -> None:
        """See once more whose game it is, after a part of it was read. All of it is theirs from then on."""
        if self._whose is not None:
            self._whose.look_again()
            self._say_whose(self._whose)

    def _say_whose(self, whose: RunAccount) -> None:
        before, self.account, self.account_certain = self.account, whose.now.key, self.certain(whose)
        if self.account != before:
            self.note(f"读到了游戏右下角的 UID{'，结果会存到这个账号' if self.account_certain else ''}。")

    def confirm_account(self) -> None:
        """See once more whose game it is, after everything was read: a UID that did not read before the scan may read now,
        and what was found is theirs. When the game showed another one at first, nobody can say whose it is, and it is
        nobody's (``MacroFailed``)."""
        if self._whose is None:
            return
        if self._whose.was_another():
            self.account, self.account_certain = None, False
            raise MacroFailed("扫描前后，游戏右下角的 UID 不一样，说不准读到的是谁的，这次没有存。请再扫描一次。")
        self._say_whose(self._whose)


class KeptReport(AccountReport):
    """What this one found the host puts into the records of that account as soon as the task has ended, whatever
    page is open or none: also what was read before the scan failed, and nothing after a stop. ``kept`` is null
    until then; the host writes there what became of it (``obsyc-account/src/scan_reports.rs``). So the account
    has to be the right one in the end, and is looked at again before a scan counts as done. What the player changed
    by hand after ``started_at`` stands, whatever was read."""

    def found(self) -> dict[str, Any]:
        return {**super().found(), "kept": None}

    def without_uid(self) -> str:
        return "这里有几个账号，说不准是谁的：扫描时还会再看，一直读不到就不存。" if several_accounts() else super().without_uid()

    def finish(self, status: str, text: str) -> None:
        if status == "succeeded":
            self.confirm_account()
        super().finish(status, text)
