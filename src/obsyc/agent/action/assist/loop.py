"""The resident assist: takes pictures of the game as long as the player plays, and shows each to the kinds of help.

Each kind says how soon it wants to look again (``help.py``), and those who are due at about the same time share a picture:
taking one costs more than looking at it. With the game behind other windows, pictures are taken only for those who can act
there. ``Hands`` says why it does not go about it like a task.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
import time as wall_time

from obsyc.agent.action.assist.facts import Assist
from obsyc.agent.action.assist.hands import Hands
from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator
from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.scheduling import PeriodicSchedule
from obsyc.agent.task_control import active_session

TOGETHER = 0.035  # those who are due within this time look at the same picture


class Loop:
    """How each kind of help gets to see a picture. What they are given is ``Assist``; none of them sees the loop."""

    schedule: PeriodicSchedule
    harvest: ResidentHarvestCoordinator

    def __init__(self, hands: Hands, kinds: Sequence[type[Help]]) -> None:
        self.hands, self.kinds, self.assist = hands, kinds, Assist(hands)
        self.helps: list[Help] = []

    # ── from beginning to end ───────────────────────────────────────────
    def run(self) -> bool:
        """Until the player stops it or closes the game. False when nothing that he wants can be done."""
        hands = self.hands
        wanted = [kind for kind in self.kinds if hands.switched_on(kind.switch, kind.by_default)]
        if not wanted:
            hands.log("未开启任何辅助功能，常驻助手已退出。")
            return True
        self.harvest = self.assist.harvest = ResidentHarvestCoordinator(harvest_stats_on=False, log_fn=lambda msg: hands.log(msg, detail=True))
        lacks: list[str] = []
        for kind in wanted:
            try:
                self.helps.append(kind(self.assist))
            except Missing as missing:
                lacks.append(str(missing))
        for text in dict.fromkeys(lacks):  # two can lack the same picture
            hands.log(text)
        if not self.helps:
            return False
        hands.log(f"常驻辅助已启动：{'、'.join(help.said for help in self.helps)}。")
        started = wall_time.monotonic()
        self.schedule = self.assist.schedule = PeriodicSchedule(
            {help.name: help.every for help in self.helps}, {help.name: help.cooldown for help in self.helps}, now=started)
        try:
            for help in self.helps:
                help.begin()
            with ExitStack() as around:
                if (session := active_session()) is not None:
                    around.enter_context(session.coalesce_stop_queries(0.2))
                    around.enter_context(session.background_observation())
                return self._turns()
        except GameWindowClosed:
            hands.log("游戏窗口已关闭，自动对话已暂停等待重连。")
            return True
        finally:
            for help in self.helps:
                try:
                    help.close()
                except Exception:
                    pass  # the others are closed all the same, and the keys come up
            self.harvest.finish_all()
            self._report(started)
            try:
                hands.window.release()
            except Exception:
                pass

    def _report(self, started: float) -> None:
        try:
            from obsyc.agent.telemetry import emit_event, record_task_metrics

            seconds = round(max(0.0, wall_time.monotonic() - started), 1)
            counts: dict[str, float] = {name: 0 for kind in self.kinds for name in kind.counts}
            for help in self.helps:
                counts |= help.counted()
            counts |= {"shore_catches": self.harvest.shore_catches, "insect_catches": self.harvest.insect_catches}
            record_task_metrics(**counts)
            if seconds >= 10.0:
                emit_event("assist_summary", {"duration_s": seconds, "enabled": sorted(help.name for help in self.helps), **counts})
        except Exception:
            pass

    # ── a turn ──────────────────────────────────────────────────────────
    def _turns(self) -> bool:
        hands, window, view = self.hands, self.hands.window, self.assist.view
        while not hands.stopped:
            if not window.window_alive():
                raise GameWindowClosed("连接的游戏窗口已经关闭。")
            if window.minimized():
                self._say(Gap.MINIMIZED)
                if not hands.pause(0.25):
                    break
                continue
            view.front, view.blind = window.foreground(), window.capture_requires_foreground
            if not view.front:
                self._say(Gap.UNFOCUSED)
            now = wall_time.monotonic()
            self.harvest.retry_activity(now)
            due = self._who_is_due(now)
            if not due:
                if not hands.pause(min(max(0.02, self.schedule.deadline() - now), 0.12)):
                    break
            elif view.front or not view.blind and any(help.behind is not None for help in due):
                self._look(due)
            else:  # nobody could do anything about a picture now
                now = wall_time.monotonic()
                for help in due:
                    self.schedule.checked(help.name, now)
                self._say(Gap.NOT_TAKEN)
        return True

    def _who_is_due(self, now: float) -> list[Help]:
        for help in self.helps:
            help.turn()
            self.schedule.intervals[help.name] = help.every
        names = self.schedule.due(now, coalesce_window=TOGETHER)
        due: list[Help] = []
        for help in self.helps:
            if help.name in names:
                if help.worth_a_picture():
                    due.append(help)
                else:
                    self.schedule.checked(help.name, now)
        return due

    def _look(self, due: list[Help]) -> None:
        asked_at = wall_time.monotonic()
        frame = self.hands.take_picture()
        if frame is None:
            self._say(Gap.FAILED)
            for help in due:
                self._missed(help)
        else:
            self._show(Picture(self.hands, frame, asked_at, wall_time.perf_counter(), self.assist.view.front), due)

    def _show(self, seen: Picture, due: list[Help]) -> None:
        """To each kind of help in its order. When one was busy for a while, there is nothing left for those after it."""
        self.assist.talk.open = False
        for help in self.helps:
            if help not in due or self._kept_from(help, seen):
                help.glance(seen)
                if help in due:
                    self._missed(help)
                continue
            came_of_it = help.look(seen)
            help.looked(came_of_it in (Look.ACTED, Look.TOOK_OVER))
            if came_of_it in (Look.TOOK_OVER, Look.IN_VAIN):
                self._after(help, help.leaves if came_of_it is Look.TOOK_OVER else None, due)
                return

    def _kept_from(self, help: Help, seen: Picture) -> bool:
        if help.hush is not None and self.assist.talk.lately(within=help.hush):
            return True
        return not (help.sees_all or (seen.usable if help.behind is None else seen.reachable))

    def _missed(self, help: Help) -> None:
        help.gap(Gap.MISSED)
        help.looked(acted=False)

    def _after(self, busy: Help, over: Gap | None, due: list[Help]) -> None:
        """Somebody was busy for a while. When only the picture is over, those behind him have missed it. When more is, everybody
        hears of it, and turns are over as well: with ``BUSY`` of those who were due with him, with ``ANEW`` all that came meanwhile.
        Whose they were does not look at once, but when he would have looked next."""
        if over is None:
            for help in self.helps[self.helps.index(busy) + 1 :]:
                if help in due:
                    self._missed(help)
            return
        self._say(over)
        now, schedule = wall_time.monotonic(), self.schedule
        for help in self.helps:
            if help is not busy and (schedule.next_check[help.name] <= now if over is Gap.ANEW else help in due):
                schedule.intervals[help.name] = help.every
                schedule.checked(help.name, now)

    def _say(self, why: Gap) -> None:
        for help in self.helps:
            help.gap(why)
