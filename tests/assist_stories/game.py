"""A made-up game for the resident assist: the controller, the window, the session and the clock, and a record of all that is
done in it.

What is on a picture, and what comes of a key, goes by the time alone, never by how often somebody looked.
"""

from __future__ import annotations

from ast import literal_eval
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time as real_time
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import numpy as np

from tests.assist_stories.screens import SIZE, Screen, Talk, draw, number_of

START = 1000.0  # what the clock says when a story begins
OLD = 2.0  # seconds: older than the longest that a key is held for picking something up
KEYS = {70: "F", 90: "Z", 32: "Space", 87: "W", 65: "A", 83: "S", 68: "D", 27: "Esc", 160: "Shift", 18: "Alt"}
CODES = {name: code for code, name in KEYS.items()}
BUTTONS = {0: "left button", 1: "right button", 2: "middle button"}


# ── a story ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Reel:
    lasts: float = 5.0
    outcome: str = "caught"  # "new_catch", "line_snapped", "timeout", "focus_lost"
    red: int = 1
    toast: bool = True
    dialogue: bool = False
    fish: str | None = "红鲑"
    radiant: bool = False
    new: bool = False
    unreadable: bool = False


@dataclass(frozen=True)
class Song:
    lasts: float = 10.0
    outcome: str = "completed"
    rounds: int = 4
    notes: int = 20
    bar: float = 1.9
    went_wrong: bool = False


@dataclass(frozen=True)
class Claim:
    lasts: float = 3.0
    got: int = 2
    daily: int = 0
    does: tuple[str, ...] = ("click",)  # what it sends on the way: "click", "wheel", "drag", "key"


class Luck:
    """How the long things turn out: in a written story as it says, and always the same."""

    def __init__(
        self, *, reel: Reel = Reel(), song: Song = Song(), claim: Claim = Claim(), meal: str = "eats", event_sent: bool = True,
    ) -> None:
        self._reel, self._song, self._claim, self._meal, self._event_sent = reel, song, claim, meal, event_sent

    def reel(self, time: float) -> Reel:
        return self._reel

    def song(self, time: float) -> Song:
        return self._song

    def claim(self, what: str, time: float) -> Claim:
        return self._claim

    def meal(self, time: float) -> str:
        """What the food key does: the player "eats", or "eats too little", the game does "nothing", or it opens the food "bag"."""
        return self._meal

    def card_unreadable(self, time: float) -> bool:
        return False

    def event_sent(self, time: float) -> bool:
        """Whether a report about something that went wrong gets out."""
        return self._event_sent


@dataclass(frozen=True)
class Takes:
    """How long each thing takes. Nothing at all in a written story, so that its times are those at which the assist looks."""

    picture: float = 0.0
    key: float = 0.0
    click: float = 0.0
    move: float = 0.0
    reading: float = 0.0  # OCR
    line: float = 0.0  # a line of the log that the player sees
    ledger: float = 0.0


def always[T](value: T) -> Callable[[float], T]:
    return lambda _time: value


@dataclass
class Story:
    """What there is to see, what the player does, and how the computer fares, at every time since the start."""

    on: frozenset[str]  # the switches, as ``Obsyc_Assist_`` has them
    shows: Callable[[float], Screen]
    until: float  # then the player stops the assist
    settings: Mapping[str, Mapping[str, object]] = field(default_factory=dict)  # by node: {"PickupFilter": {"mode": "hold"}}
    keys: Mapping[str, str] = field(default_factory=dict)  # those that the player has changed: {"skip": "MouseLeft"}
    missing: frozenset[str] = frozenset()  # picture files that are not there
    size: tuple[int, int] = SIZE
    takes: Takes = Takes()
    luck: Luck = field(default_factory=Luck)
    in_front: Callable[[float], bool] = always(True)
    minimized: Callable[[float], bool] = always(False)
    holds: Callable[[float], frozenset[int]] = always(frozenset())  # keys that the player holds down
    closed: float = math.inf  # then the game is closed
    seen_behind: bool = True  # pictures can be taken behind other windows
    capturable: Callable[[float], bool] = always(True)  # and just now as well
    camera: Callable[[float], str] = always("ok")  # or "failed", "empty", "size"
    goes_out: Callable[[float], bool] = always(True)  # what is sent reaches the game
    session: bool = True


# ── what became of it ───────────────────────────────────────────────────
class Note(NamedTuple):
    time: float
    kind: str
    what: str


@dataclass
class Played:
    """All that the assist did, one after the other. ``asked`` counts how often each recogniser was shown a picture."""

    notes: list[Note]
    asked: Counter[str]

    def of(self, *kinds: str) -> list[str]:
        return [f"{note.time:.2f} {note.what}" for note in self.notes if note.kind in kinds]

    @property
    def sent(self) -> list[str]:
        """What reached the game, or would have."""
        return self.of("sent")

    @property
    def looked(self) -> list[float]:
        """When it took a picture. Those within a reel, a song or a claim are not counted."""
        return [round(note.time, 2) for note in self.notes if note.kind == "looked"]

    @property
    def said(self) -> list[str]:
        """The lines of the log, without their times."""
        return [note.what for note in self.notes if note.kind in ("said", "logged")]

    @property
    def ledger(self) -> list[str]:
        return self.of("ledger")

    @property
    def counts(self) -> dict[str, float]:
        return next(literal_eval(note.what) for note in self.notes if note.kind == "counts")


class World:
    """The game, the window and the computer while a story is played."""

    def __init__(self, story: Story) -> None:
        self.story = story
        self.time = 0.0
        self.notes: list[Note] = []
        self.asked: Counter[str] = Counter()
        self.taken: list[float] = []  # when each picture was taken, by its number
        self.meals: list[tuple[float, str]] = []
        self.bag_closed = -1.0
        self.busy = False  # in a reel, a song or a claim
        self.busy_since = -1.0  # when the last one began
        self.reel = Reel()  # the last one
        self.controller, self.window = Controller(self), Window(self)
        self._read_at, self._reads = -1.0, 0
        wide, high = story.size
        self.squeeze = min(1.0, 16 / 9 * high / wide), min(1.0, 9 / 16 * wide / high)

    def note(self, kind: str, what: object, *, takes: float = 0.0) -> None:
        self.notes.append(Note(self.time, "meanwhile" if self.busy and kind in ("sent", "looked") else kind, str(what)))
        self.time += takes

    @property
    def stopping(self) -> bool:
        return self.time >= self.story.until - 1e-9

    def clock(self) -> float:
        """It stands still while the assist thinks. Read again and again without anything between, it creeps on: a helper that
        waits for the last bit of a rounding error would wait for ever."""
        if self.time != self._read_at:
            self._read_at, self._reads = self.time, 0
        self._reads += 1
        if self._reads > 400:
            self.time += 1e-6
        return START + self.time

    def sleep(self, seconds: float) -> None:
        self.time += max(0.0, float(seconds))

    def on(self, picture: np.ndarray | None, asked: str, *, wide: float | None = None, high: float | None = None) -> Screen:
        """What is on this picture, for the recogniser of ``asked``. One that takes the window for another shape than it is
        recognises nothing."""
        self.asked[asked] += 1
        if picture is not None and not self.busy and (self.when(picture) < self.busy_since or self.time - self.when(picture) > OLD):
            self.note("too late", f"{asked}{self.since(picture)}")  # somebody was busy since, and this one was not told
        for knows, real in ((wide, self.squeeze[0]), (high, self.squeeze[1])):
            if knows is not None and abs(knows - real) > 0.01:
                return Screen()
        return self.story.shows(self.time if picture is None else self.when(picture))

    def when(self, picture: np.ndarray) -> float:
        return self.taken[number_of(picture)]

    def since(self, picture: np.ndarray | None) -> str:
        return "" if picture is None else f", picture of {self.when(picture):.2f}"


class Job:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self) -> Job:
        return self


class Controller:
    connected = True
    info: Mapping[str, object] = {}

    def __init__(self, world: World) -> None:
        self.world, self.cached_image = world, None
        self.resolution = world.story.size

    def _send(self, what: str, takes: float) -> Job:
        reaches = self.world.story.goes_out(self.world.time)
        self.world.note("sent", what if reaches else f"{what} (refused)", takes=takes)
        return Job(reaches)

    def post_screencap(self) -> Job:
        world, story = self.world, self.world.story
        how = story.camera(world.time)
        world.note("looked", "" if how == "ok" else how)
        if how == "ok":
            self.cached_image = draw(story.shows(world.time), story.size, len(world.taken))
            world.taken.append(world.time)
        elif how == "size":
            self.cached_image = np.zeros((600, 800, 3), np.uint8)
        elif how == "empty":
            self.cached_image = None
        world.time += story.takes.picture
        return Job(how != "failed")

    def post_click_key(self, code: int) -> Job:
        world = self.world
        job, time = Job(world.story.goes_out(world.time)), world.time
        if job.succeeded and KEYS.get(code) == "Z":
            world.meals.append((time, world.story.luck.meal(time)))
        if job.succeeded and KEYS.get(code) == "Esc":
            world.bag_closed = time
        return self._send(KEYS.get(code, str(code)), world.story.takes.key)

    def post_key_down(self, code: int) -> Job:
        return self._send(f"{KEYS.get(code, code)} down", self.world.story.takes.move)

    def post_key_up(self, code: int) -> Job:
        return self._send(f"{KEYS.get(code, code)} up", self.world.story.takes.move)

    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> Job:
        return self._send(f"click {x},{y}", self.world.story.takes.click)

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> Job:
        return self._send(f"cursor to {x},{y}", self.world.story.takes.move)

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> Job:
        return self._send(f"press {x},{y}", self.world.story.takes.move)

    def post_touch_up(self, contact: int = 0) -> Job:
        return self._send("let go", self.world.story.takes.move)

    def post_swipe(self, *way: int, **_how: object) -> Job:
        return self._send(f"drag {way}", self.world.story.takes.click)

    def post_scroll(self, dx: int, dy: int) -> Job:
        return self._send(f"wheel {dy}", self.world.story.takes.move)


class Window:
    """The game's window, as the input adapter knows it."""

    supports_background_window_messages = True

    def __init__(self, world: World) -> None:
        self.world = world
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self.capture_requires_foreground = not world.story.seen_behind

    def window_alive(self) -> bool:
        return self.world.time < self.world.story.closed

    def minimized(self) -> bool:
        return self.world.story.minimized(self.world.time)

    def foreground(self) -> bool:
        return self.world.story.in_front(self.world.time) and not self.minimized()

    poll_input_focus = foreground

    def capturable(self) -> bool:
        return self.world.story.capturable(self.world.time)

    def _send(self, what: str) -> bool:
        reaches = self.world.story.goes_out(self.world.time)
        self.world.note("sent", what if reaches else f"{what} (refused)")
        return reaches

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        reaches = self._send(BUTTONS[button])
        if self.world.story.takes.click:
            self.world.time += seconds
        return reaches

    def click_window_key(self, key: int, pause: Callable[[float], object] | None = None, seconds: float = 0.05) -> bool:
        reaches = self._send(f"{KEYS.get(key, key)} to the window")
        if self.world.story.takes.key:
            (pause or self.world.sleep)(seconds)
        return reaches

    def click_window_pos(self, x: int, y: int, pause: Callable[[float], object] | None = None, seconds: float = 0.06, *,
                         with_cursor_pos: bool = True, hold_alt: bool = False, ref_size: tuple[int, int] = SIZE) -> bool:
        reaches = self._send(f"click {x},{y} to the window")
        if self.world.story.takes.click:
            (pause or self.world.sleep)(seconds)
        return reaches

    @contextmanager
    def restore_cursor(self) -> Generator[None]:
        yield
        self.world.note("sent", "gives the cursor back")

    def release_key(self, key: int, *, strict: bool = False) -> None:
        self.world.note("sent", f"{KEYS.get(key, key)} up")
        self.held.discard(key)

    def force_release_mouse(self, button: int = 0) -> None:
        self.world.note("sent", f"{BUTTONS[button]} up")

    def release(self) -> None:
        self.world.note("closed", "lets go of all keys")
        self.held.clear()


class Session:
    """Whether the assist was stopped, and that it goes on behind other windows."""

    generation = 0
    waiting = False
    frame_failure = None

    def __init__(self, world: World) -> None:
        from obsyc.agent.game_view import DisplayProfile

        self.world, self.controller = world, world.controller
        self.display_profile = DisplayProfile.FULLSCREEN if world.squeeze[1] < 1 else DisplayProfile.WINDOWED
        self.evidence = SimpleNamespace(saved=0, remember_frame=lambda *_: None, save=lambda *what, **_: world.note("evidence", what[0]))

    def background_mode(self) -> bool:
        return True

    def set_allow_background(self, _allow: bool) -> None:
        pass

    def register(self, _inputs: object) -> None:
        pass

    def stopped(self, *, fresh: bool = False) -> bool:
        return self.world.stopping

    def active_seconds(self) -> float:
        return START + self.world.time

    def wait(self, _adapter: object = None, *, require_foreground: bool = False, allow_background: bool = False) -> None:
        """What a task does and the assist should never have to: wait until the player is back in the game."""
        from obsyc.agent.task_control import TaskStopped

        world = self.world
        if not world.stopping and require_foreground and not world.window.foreground():
            world.note("waits", "until the game is in front")
            while not world.stopping and world.window.window_alive() and not world.window.foreground():
                world.time += 0.05
        if world.stopping or not world.window.window_alive():
            raise TaskStopped("stopped")

    @contextmanager
    def coalesce_stop_queries(self, interval: float = 0.05) -> Generator[None]:
        self.world.note("made", f"asks every {interval} s whether it was stopped")
        yield

    @contextmanager
    def background_observation(self) -> Generator[None]:
        self.world.note("made", "goes on behind other windows")
        yield
        self.world.note("closed", "no longer goes on behind other windows")


# ── playing it ──────────────────────────────────────────────────────────
NOW: World | None = None


def playing() -> World:
    """The one in which a story is played just now."""
    assert NOW is not None, "only while a story is played"
    return NOW


def _context(world: World) -> Any:
    from obsyc.agent.game_keys import node_name

    story = world.story
    settings: Mapping[str, Mapping[str, object]] = {"Rhythm_Audio": {"value": True}, **story.settings}
    nodes: dict[str, Mapping[str, object]] = {f"Obsyc_Assist_{name}": values for name, values in settings.items()}
    nodes |= {node_name(name): {"key": key} for name, key in story.keys.items()}

    def node(name: str) -> dict[str, object]:
        values = dict(nodes.get(name, {}))
        if name.startswith("Obsyc_Assist_"):
            values.setdefault("value", name.removeprefix("Obsyc_Assist_") in story.on)
        return {"action": {"param": {"custom_action_param": values}}}

    class Tasker:
        controller = world.controller
        stopping = property(lambda self: world.stopping)

    return SimpleNamespace(tasker=Tasker(), get_node_data=node, run_task=lambda *_what, **_how: None)


def play_story(story: Story) -> Played:
    """Within ``stand_ins``. It starts the assist as the client does, by the name that the task is registered under."""
    global NOW
    from obsyc.agent import task_control
    from obsyc.agent.registration import _ACTION_TYPES

    action = _ACTION_TYPES["obsyc.exploration"]
    world = NOW = World(story)
    token = task_control._ACTIVE.set(Session(world) if story.session else None)
    clock: dict[str, Any] = dict.fromkeys(("monotonic", "perf_counter", "time"), world.clock)
    clock |= {"sleep": world.sleep, "time_ns": lambda: int(world.clock() * 1e9)}
    try:
        with patch.multiple(real_time, **clock):
            answer = action.run.__wrapped__(action(), _context(world), SimpleNamespace(custom_action_param={}))
        world.note("ended", answer)
    except Exception as error:
        world.note("ended", f"in {type(error).__name__}: {error}")
    finally:
        task_control._ACTIVE.reset(token)
        NOW = None
    return Played(world.notes, world.asked)
