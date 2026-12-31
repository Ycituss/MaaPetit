"""Everything outside of the assist that it looks through or writes to, and what stands in for it while a story is played.

One function for each thing there is to see. A kind of help with a recogniser of its own gets a stand-in here as well: it says
what a ``Screen`` shows, and nothing else, for the story has to play the same to an older version of the assist.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.assist_stories.game import CODES, START, playing
from tests.assist_stories.screens import Screen, Talk


def _at(scale: Callable[[], float] | None) -> float:
    """What a recogniser knows of the window's shape: nothing, when nobody told it how to ask."""
    return 1.0 if scale is None else scale()


def _there(name: str) -> property:
    """Whether the picture files of a recogniser are there."""
    return property(lambda _self: name not in playing().story.missing)


@contextmanager
def _long(what: str, seconds: float) -> Generator[None]:
    world = playing()
    world.note("sent", f"{what} ({seconds:g} s)")
    world.busy, world.busy_since = True, world.time
    try:
        yield
    finally:
        world.busy = False


# ── what there is to see ────────────────────────────────────────────────
def a_dialogue():
    from obsyc.agent.shared import dialogue

    class DialogueDetector(dialogue.DialogueDetector):
        ready = _there("dialogue")

        def _load_templates(self) -> None:
            pass

        def _on(self, picture: np.ndarray) -> Screen:
            return playing().on(picture, "talk", wide=_at(self._horizontal_scale_fn), high=_at(self._vertical_scale_fn))

        def detect(self, frame, *, include_waiting=False):
            screen = self._on(frame)
            talk = screen.talk or Talk()
            if screen.other_prompt or talk.waits is None or talk.waits == "waiting" and not include_waiting:
                return None
            return dialogue.DialogueHit(talk.waits, talk.waits, 0.99, 0.99, box=talk.answers[0] if talk.answers else None,
                                        choice_count=len(talk.answers), choice_boxes=talk.answers)

        def has_overworld_interact_f(self, frame):
            return self._on(frame).other_prompt

        def has_bubble_body(self, frame):
            return self._on(frame).talk is not None

    return {dialogue.DialogueDetector: DialogueDetector}


def a_prompt():
    """The one beside [F], for what can be picked up."""
    from obsyc.agent.action.assist import pickup_prompt

    class PickupDetector(pickup_prompt.PickupDetector):
        ready = _there("pickup")

        def _load_bgr(self, filename):
            return None

        def detect(self, frame, runtime=None):
            words = playing().on(frame, "prompt", wide=_at(self._horizontal_scale_fn)).prompt
            return pickup_prompt.PickupHit("template", words) if words and self.is_whitelisted(words) else None

    return {pickup_prompt.PickupDetector: PickupDetector}


def running_and_jumping():
    from obsyc.agent import jump_vision
    from obsyc.agent.navigation import beacon_nav

    def sprint_button_state(frame, *, vertical_scale=1.0, horizontal_scale=1.0):
        return playing().on(frame, "running", wide=horizontal_scale, high=vertical_scale).running

    def has_jump_prompt(frame, *, vertical_scale=1.0, horizontal_scale=1.0):
        return playing().on(frame, "jump", wide=horizontal_scale, high=vertical_scale).jump

    return {beacon_nav.sprint_button_state: sprint_button_state, jump_vision.has_jump_prompt: has_jump_prompt}


def tongs_and_net():
    from obsyc.agent import tongs_vision

    def extract_yellow_catch_candidates(frame):
        return [(100, 100, 20, 20)] if playing().on(frame, "yellow").yellow else []

    def tool(name):
        class ToolVision:
            ready = _there(name)

            def detect(self, frame, *, candidates=None):
                return SimpleNamespace(icon_score=0.9) if playing().on(frame, name).yellow in (name, "both") else None

        return ToolVision

    return {
        tongs_vision.extract_yellow_catch_candidates: extract_yellow_catch_candidates,
        tongs_vision.TongsVision: tool("tongs"),
        tongs_vision.BugNetVision: tool("net"),
    }


def fishing():
    from obsyc.agent import coastal_vision, fishing_vision

    class FishingVision:
        bite_ready, tool_tab_ready, rod_action_ready = _there("bite"), _there("tab"), _there("rod")

        def __init__(self, *, fullscreen=False, horizontal_scale_fn=None):
            self.wide = horizontal_scale_fn
            playing().note("made", f"sees fish{' in full screen' if fullscreen else ''}")

        def is_tool_visible(self, frame):
            return playing().on(frame, "tab", wide=_at(self.wide)).tab

        def is_fishing_rod_active(self, frame):
            return playing().on(frame, "line_out", wide=_at(self.wide)).line_out

        def detect_assist_bite(self, frame, *, tab_visible=None):
            return SimpleNamespace(kind="bite") if playing().on(frame, "bite", wide=_at(self.wide)).bite and not tab_visible else None

    def run_reel_loop(
        adapter, vision, *, capture_frame, sleep_fn, is_stopped, now_fn, detect_dialogue=None, detect_reticle=None, reel_timeout=45.0,
        allow_background=True, horizontal_scale=1.0,
    ):
        world = playing()
        reel, behind = world.story.luck.reel(world.time), not adapter.foreground()
        world.reel = reel
        sees = f"dialogues: {detect_dialogue is not None}, the reticle: {detect_reticle is not None}, scale {horizontal_scale:.3f}"
        world.note("made", f"reel: at most {reel_timeout} s, behind other windows: {allow_background}, sees {sees}")
        pictures = []
        with _long("reels in", reel.lasts):
            end = now_fn() + reel.lasts
            while now_fn() < end and not is_stopped():
                if (picture := capture_frame()) is not None:
                    pictures.append(picture)
                if sleep_fn(0.1 if reel.lasts < 1 else 0.5) is False:
                    break
        return fishing_vision.ReelResult(outcome=reel.outcome, red_events=reel.red, used_background=behind,
                                         dialogue_frame=pictures[-1] if pictures and reel.dialogue else None,
                                         catch_toast_frames=tuple(pictures[:2]) if reel.toast else ())

    def recognize_catch_info(runtime, *, dialogue_frame=None, toast_frames=(), live_fallback=True):
        world = playing()
        reel = world.reel
        what = f"the catch, dialogue: {dialogue_frame is not None}, toasts: {len(toast_frames)}, live: {live_fallback}"
        world.note("read", what, takes=world.story.takes.reading)
        if reel.unreadable:
            raise RuntimeError("unreadable")
        return SimpleNamespace(name=reel.fish, is_radiant=reel.radiant, has_new_cue=reel.new)

    def wait_for_catch_dialogue_settle(runtime, detect, frame):
        playing().note("read", "waits for the catch's dialogue", takes=5 * playing().story.takes.reading)
        return frame, None

    return {
        fishing_vision.FishingVision: FishingVision,
        fishing_vision.run_reel_loop: run_reel_loop,
        fishing_vision.recognize_catch_info: recognize_catch_info,
        fishing_vision.wait_for_catch_dialogue_settle: wait_for_catch_dialogue_settle,
        fishing_vision.inspect_catch_toast_rarity: lambda frames, *, horizontal_scale=1.0: ("purple", None),
        fishing_vision.is_cast_line_active: lambda vision, frame: playing().on(frame, "line_out").line_out,
        fishing_vision.tool_tab_match_scores: lambda frame, template, *, roi=None: (1.0, 1.0) if playing().on(frame, "tab").tab else (0.0, 0.0),
        coastal_vision.CoastalVision: lambda: SimpleNamespace(reticle_ready="reticle" not in playing().story.missing),
    }


def eating():
    from obsyc.agent import ui_overlays
    from obsyc.agent.stamina import engine, models, vision as food_vision

    class FoodVision:
        ready, toast_ready = _there("food"), True

        def __init__(self, *, runtime=None):
            self.bag_backoff = models.FoodBagBackoff()

        def is_hud_visible(self, frame):
            return self._look(frame).hud_visible

        def inspect_resident(self, frame, *, hud_clear, now):
            return self._look(frame)

        def _look(self, frame):
            world = playing()
            screen, time = world.on(frame, "strength"), world.when(frame)
            sees = not any(what.startswith("eats") and 0.2 <= time - at < 2.2 for at, what in world.meals) and not in_the_food_bag(time)
            full = any(what == "eats" and time - at < 7 for at, what in world.meals)
            return food_vision.FoodStatus(sees, sees and screen.hungry and not full, sees and screen.food, low_stamina_toast=screen.too_weak)

        def eat_rejected(self, frame):
            return playing().on(frame, "not_now").not_now

    def in_the_food_bag(time):
        world = playing()
        opened_by_mistake = any(what == "bag" and 0.3 <= time - at < 5 and not at < world.bag_closed <= time for at, what in world.meals)
        return opened_by_mistake or world.story.shows(time).bag

    return {
        food_vision.FoodVision: FoodVision,
        engine.is_food_bag: lambda frame, scale=1.0: in_the_food_bag(playing().when(frame)),
        engine.resolve_resident_prompt: lambda runtime, frame: playing().on(frame, "eats_anyway").eats_anyway,
        ui_overlays.is_map_overlay_frame: lambda frame: playing().on(frame, "covered").covered == "map",
        ui_overlays.detect_incoming_call_popup: lambda frame: (1, 1) if playing().on(frame, "covered").covered == "call" else None,
        ui_overlays.has_blocking_popup_cue: lambda frame: playing().on(frame, "covered").covered == "popup",
    }


def the_rhythm_challenge():
    from obsyc.agent import rhythm_audio_runtime, rhythm_charts, rhythm_song_card, rhythm_vision

    class RhythmVision:
        ready = _there("rhythm")

        def __init__(self, *, vertical_scale_fn=None, horizontal_scale_fn=None):
            self.high, self.wide = vertical_scale_fn, horizontal_scale_fn

        def detect_banner(self, frame):
            phase = playing().on(frame, "song", wide=self.wide and self.wide(), high=_at(self.high)).song
            return SimpleNamespace(phase=phase) if phase else None

    def run_rhythm_session(
        adapter, controller, vision, *, capture_frame, sleep_fn, is_stopped, now_fn, initial_phase, initial_frame, initial_ts, audio, log_fn,
        song, charts,
    ):
        world = playing()
        played = world.story.luck.song(world.time)
        in_time = abs(initial_ts - START - world.when(initial_frame) - world.story.takes.picture) < 0.001
        world.note("made", f"song: {initial_phase}, timed by {'its' if in_time else 'no'} picture, by ear: {audio is not None}, {song}, {charts}")
        with _long("plays the song", played.lasts):
            log_fn("playing")
            end = now_fn() + played.lasts
            while now_fn() < end and not is_stopped():
                capture_frame()
                if is_stopped():  # asked again before each key, as in ``_tap_key``
                    break
                controller.post_key_down(CODES["A"])
                if sleep_fn(0.1 if played.lasts < 1 else 0.5) is False:
                    break
                controller.post_key_up(CODES["A"])
        report = SimpleNamespace(event=lambda **what: {"failure": "x", **what} if played.went_wrong else None)
        return SimpleNamespace(rounds=played.rounds, notes_played=played.notes, avg_bar_sec=played.bar, outcome=played.outcome, report=report)

    def load_library():
        if "charts" in playing().story.missing:
            raise RuntimeError("no charts")
        return "charts"

    class SongCardReader:
        ready = _there("card")

        def __init__(self, library, *, vertical_scale_fn=None, horizontal_scale_fn=None):
            self.high, self.wide, self.read_at = vertical_scale_fn, horizontal_scale_fn, None

        def note_cue(self, time):
            playing().note("read", f"hears a song card {time - START - playing().time:.4f}")

        def poll(self, frame, now, ocr):
            world = playing()
            if not world.on(frame, "song_card", wide=self.wide and self.wide(), high=_at(self.high)).song_card or self.read_at is not None and now - self.read_at < 5:
                return None
            if world.story.luck.card_unreadable(world.time):
                raise RuntimeError("card unreadable")
            self.read_at = now
            return SimpleNamespace(label="a song")

        def take(self, now):
            return None if self.read_at is None else f"card of {now - self.read_at:.4f} s ago"

    class RhythmAudioRuntime:
        def __init__(self, process_id=None, *, charts=None):
            self.capture, self.error, self.heard = SimpleNamespace(source="process"), "no sound", -9.0

        def start(self, stopped=None):
            playing().note("made", "listens to the game", takes=3 * playing().story.takes.reading)
            return "audio" not in playing().story.missing

        def song_card_cue(self):
            world = playing()
            if not world.story.shows(world.time).song_card or world.time - self.heard < 4:
                return None
            self.heard = world.time
            return START + world.time

        def stop(self):
            playing().note("closed", "no longer listens")

    return {
        rhythm_vision.RhythmVision: RhythmVision,
        rhythm_vision.run_rhythm_session: run_rhythm_session,
        rhythm_charts.load_library: load_library,
        rhythm_song_card.SongCardReader: SongCardReader,
        rhythm_audio_runtime.RhythmAudioRuntime: RhythmAudioRuntime,
    }


def stove_and_workbench():
    """The pages. What follows from them their controllers know."""
    from obsyc.agent.action.assist import crafting_vision
    from obsyc.agent.cooking import vision as cooking_vision
    from obsyc.agent.shared import cutscene
    from obsyc.agent.template_detector import TemplateHit

    def seen(kind, where=(10, 10)):
        return TemplateHit(kind, where, 0.91, 0.92)

    def detect_skip(self, frame):
        screen = playing().on(frame, "skip", wide=self.horizontal_scale(), high=self.vertical_scale())
        return seen("skip") if "skip" in (screen.stove, screen.bench) else None

    class SkipBadge(cutscene.SkipBadge):
        skip_ready = _there("skip")

    SkipBadge.detect_skip = detect_skip

    class CookingVision(cooking_vision.CookingVision):
        ready = _there("cooking")

        def _page(self, frame, *pages):
            page = playing().on(frame, "stove", wide=self.horizontal_scale(), high=self.vertical_scale()).stove
            return seen(page) if page in pages else None

        def detect_cook_button(self, frame):
            return self._page(frame, "menu")

        def detect_explore_button(self, frame):
            return None

        def detect_question(self, frame):
            return self._page(frame, "question")

        def detect_reward(self, frame):
            return self._page(frame, "reward")

        def detect_reward_title(self, frame):
            return 0.9 if self._page(frame, "title") else None

    CookingVision.detect_skip = detect_skip

    class CraftingVision(crafting_vision.CraftingVision):
        ready = _there("crafting")

        def _page(self, frame, page, where=(10, 10)):
            return seen(page, where) if playing().on(frame, "bench", wide=self.horizontal_scale()).bench == page else None

        def detect_confirm_button(self, frame):
            return self._page(frame, "menu")

        def detect_complete(self, frame):
            return self._page(frame, "complete", (800, 640))

    return {
        cutscene.SkipBadge: SkipBadge,
        cooking_vision.CookingVision: CookingVision,
        crafting_vision.CraftingVision: CraftingVision,
    }


def footprints_and_album():
    from obsyc.agent import claim_assist

    class CollectionAssistVision:
        ready, badge_template = _there("badge"), "badge"

        def __init__(self, *, horizontal_scale_fn=None):
            self.wide = horizontal_scale_fn

        def scan_gift_badges(self, frame):
            return [(5, 5)] if playing().on(frame, "gifts", wide=_at(self.wide)).gifts else []

        def has_footprints_cue(self, frame, *, badges, horizontal_scale):
            return bool(badges) and playing().on(frame, "footprints", wide=horizontal_scale).gifts in ("footprints", "both")

        def has_encyclopedia_cue(self, frame, *, badges):
            return bool(badges) and playing().on(frame, "album").gifts in ("album", "both")

        def header_signature(self, frame, roi):
            screen = playing().on(frame, "how the page looks")
            is_title = roi[1] < 40 and roi[3] < 200
            return np.full((2, 2), 50 * (screen.head if is_title else screen.page) + roi[0], np.int16)

        @staticmethod
        def sig_changed(prev, curr):
            return prev is None or curr is None or float(np.abs(prev - curr).mean()) >= 4.0

    def claims(what, answer):
        def claim(runtime, badge_tpl, *, capture_fn, click_fn, sleep_fn, is_stopped, **how):
            world = playing()
            claimed = world.story.luck.claim(what, world.time)
            can = sorted(name for name, given in how.items() if callable(given))
            world.note("made", f"{what}: {sorted((name, given) for name, given in how.items() if name not in can)}, with {can}")
            with _long(f"claims {what}", claimed.lasts):
                end = world.time + claimed.lasts
                ways = {"click": lambda: click_fn(600, 300, 0.25), "wheel": lambda: how["scroll_fn"](640, 380, -120, 4, 0.25),
                        "drag": lambda: how["swipe_fn"](640, 540, 640, 240, 160, 0.25), "key": lambda: how["press_key_fn"](CODES["Esc"], 0.25)}
                for do in claimed.does:
                    if is_stopped():
                        break
                    capture_fn()
                    if do == "click" or {"wheel": "scroll_fn", "drag": "swipe_fn", "key": "press_key_fn"}[do] in how:
                        ways[do]()
                while world.time < end - 1e-9 and not is_stopped() and sleep_fn(min(0.5, end - world.time)) is not False:
                    pass
            return answer(claimed)

        return claim

    def says(*titles):
        return lambda runtime, frame: runtime.find_text(titles, roi=claim_assist.ENCYCLOPEDIA_HEADER_ROI, frame=frame) is not None

    return {
        claim_assist.CollectionAssistVision: CollectionAssistVision,
        claim_assist.claim_footprints_current_page: claims("the footprints", lambda claimed: (claimed.got, claimed.daily)),
        claim_assist.claim_encyclopedia_main_page: claims("the album", lambda claimed: claimed.got),
        claim_assist.claim_encyclopedia_collection_value_page: claims("the album's value", lambda claimed: claimed.got),
        claim_assist.claim_encyclopedia_category_page: claims("a page of the album", lambda claimed: claimed.got),
        claim_assist.is_encyclopedia_main_header: says("万象收藏"),
        claim_assist.is_encyclopedia_value_header: says("收藏值"),
        claim_assist.is_encyclopedia_bar_expanded: lambda frame, scale=1.0: playing().on(frame, "bar", wide=scale).page % 2 == 0,
    }


def the_fertilizer_page():
    from obsyc.agent.action.assist.kinds import fertilizer

    class FertilizerWatcher:
        """The real one lets a thread watch the mouse as long as the page is open (``sampler``)."""

        def __init__(self, runtime):
            self.sampler, self.interval = None, 0.35

        def reset(self):
            if self.sampler is not None:
                playing().note("fertilizer", "lets go of the page")
            self.sampler, self.interval = None, 0.35

        def observe(self, frame, capture_started):
            world = playing()
            if not world.on(frame, "fertilizer").fertilizer:
                self.reset()
                return
            in_time = abs(capture_started - START - world.when(frame)) < 0.001
            world.note("fertilizer", f"looks at the page{world.since(frame)}{'' if in_time else ', told another time'}")
            if self.sampler is None:
                self.sampler, self.interval = object(), 0.09
                world.time += 2 * world.story.takes.reading

    return {fertilizer.FertilizerWatcher: FertilizerWatcher}


# ── where it writes to ──────────────────────────────────────────────────
def the_ledgers():
    from obsyc.agent.action.assist import harvest_ledgers

    class ResidentHarvestCoordinator:
        def __init__(self, *, harvest_stats_on, log_fn=None):
            playing().note("made", f"ledgers, watches for catches: {'HarvestStats' in playing().story.on}")
            self.watches, self.log_fn = harvest_stats_on, log_fn
            self.shore_catches = self.insect_catches = 0
            self.pending, self.line = None, False

        def watch(self):
            self.watches = True

        def activity(self, scene):
            world = playing()
            world.note("ledger", f"now: {scene}")
            self.pending = scene, world.time + 1.1

        def retry_activity(self, now):
            if self.pending and now - START >= self.pending[1]:
                playing().note("ledger", f"still: {self.pending[0]}")
                self.pending = None

        def observe_toast(self, runtime, frame, now):
            world = playing()
            gained = self.watches and world.on(frame, "gain").gain
            if gained:
                world.note("ledger", f"a gain{world.since(frame)}", takes=world.story.takes.ledger)
                self.shore_catches += 1
                self.log_fn("a gain")
            return gained

        def observe_dialogue(self, runtime, probe_frame, now, *, dialogue_sig=None, sig_changed=True):
            if self.watches:
                self.line = True
                playing().note("ledger", f"reads a line{playing().since(probe_frame)}", takes=playing().story.takes.ledger)

        def reset_dialogue_sig(self):
            if self.line:
                self.line = False
                playing().note("ledger", "the line is gone")

        def record_assist_fishing_reel(self, *, used_background):
            playing().note("ledger", f"a reel{' behind other windows' if used_background else ''}")

        def record_assist_fishing_catch(
            self, runtime, *, probe_frame, caught_name, rarity, is_radiant, is_new, red_events, used_background, now, timing=None,
        ):
            what = f"caught {caught_name}, {rarity}, radiant: {is_radiant}, new: {is_new}, red: {red_events}"
            playing().note("ledger", f"{what}{playing().since(probe_frame)}")

        def record_assist_fishing_uncaught_reel(self, runtime, *, probe_frame, used_background, timed_out):
            playing().note("ledger", f"caught nothing, too long: {timed_out}{playing().since(probe_frame)}")

        def finish_all(self):
            playing().note("closed", "the ledgers")

    return {harvest_ledgers.ResidentHarvestCoordinator: ResidentHarvestCoordinator}


def log_and_statistics():
    from obsyc.agent import telemetry
    from obsyc.agent.daily import runtime

    def write_message(text, display):
        world = playing()
        world.note("said" if display else "logged", text, takes=world.story.takes.line if display else 0.0)
        return True

    def emit_event(kind, data):
        world = playing()
        world.note("event", f"{kind} {dict(sorted(data.items()))}")
        return world.story.luck.event_sent(world.time)

    return {
        runtime.write_message: write_message,
        telemetry.emit_event: emit_event,
        telemetry.record_task_metrics: lambda **counts: playing().note("counts", dict(sorted(counts.items()))),
        telemetry.get_perf_summary: lambda: {"capture_ms_p50": 12, "capture_ms_p95": 20},
    }


def label_window():
    from obsyc.agent.action.assist.kinds import labels

    class Window:
        interval = 0.20

        def __init__(self, info, pairs):
            self.pairs = pairs

        def start(self):
            playing().note("overlay", "pairs" if self.pairs else "labels")

        def check(self):
            pass

        def submit(self, frame):
            if frame is not None:
                playing().note("label frame", frame.shape[:2])

        def close(self):
            playing().note("overlay", "closed")

    return {labels.make_labels: Window}


def window_and_keyboard():
    from obsyc.agent import mouse_guard
    from obsyc.agent.daily import runtime

    player = SimpleNamespace(GetAsyncKeyState=lambda code: 0x8000 if code in playing().story.holds(playing().time) else 0)
    return {
        runtime.create_foreground_input: lambda controller, stopped, bindings=None: playing().window,
        mouse_guard._apis: lambda: (player, None),
    }


ALL = (
    a_dialogue, a_prompt, running_and_jumping, tongs_and_net, fishing, eating, the_rhythm_challenge, stove_and_workbench, footprints_and_album,
    the_fertilizer_page, the_ledgers, log_and_statistics, window_and_keyboard, label_window,
)


def _ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto", unfiltered=False):
    from obsyc.agent.img_types import OCRHit

    world = playing()
    screen = world.on(frame, "ocr")
    world.note("read", f"at {tuple(roi)}", takes=world.story.takes.reading)
    if tuple(roi)[1] < 40:
        return [OCRHit(screen.title, (80, 30, 100, 30))] if screen.title else []
    return [OCRHit(words, (900, 400, 90, 30)) for words in (screen.talk.words if screen.talk else ())]


# ── putting them in place ───────────────────────────────────────────────
def _exchange(these: Iterable[tuple[object, object]]) -> None:
    """Put one thing in the place of another in every module of the program, under whatever name it has it."""
    instead = {id(old): new for old, new in these}
    for name, module in list(sys.modules.items()):
        if name.startswith("obsyc."):
            for key, value in list(vars(module).items()):
                if id(value) in instead:
                    setattr(module, key, instead[id(value)])


@contextmanager
def stand_ins() -> Generator[None]:
    import obsyc.agent.action.exploration  # noqa: F401  what the program has loaded gets them
    from obsyc.agent.daily.runtime import Runtime

    pairs = [pair for of_one_thing in ALL for pair in of_one_thing().items()]
    _exchange(pairs)
    try:
        with patch.object(Runtime, "ocr", _ocr):
            yield
    finally:
        _exchange((new, old) for old, new in pairs)
