"""Hold the resident assist against an earlier version of itself, on stories by chance:

    uv run --frozen python -m tests.assist_stories --against upstream/main

It plays 3,000 stories to the ``src`` of both, a few minutes in four processes, and shows where they first go apart. For a
change that is to leave the assist as it is, that is nowhere. For any other, what it shows is what the player would notice.
One more kind of help leaves the others as they are, and that shows as long as it is not in ``SWITCHES`` (``chance.py``) yet.
``--stories`` and ``--processes`` say how many. ``--show 17`` prints a story by its number, as this version plays it.

Both play the stories of this checkout, each with its own stand-ins (``outside.py``), since these go by the files of the
program. The names of the kinds of help in the line that says what is on, and what is made ready before it or closed at the
end, may stand in another order.
"""

from __future__ import annotations

import argparse
from ast import literal_eval
from collections import Counter
from collections.abc import Iterable, Sequence
import io
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from tests.assist_stories.chance import BLINKS, story
from tests.assist_stories.game import Note, Played, play_story
from tests.assist_stories.outside import stand_ins

ROOT = Path(__file__).resolve().parents[2]
STARTED = "常驻辅助已启动："
LAST = {"closed", "counts", "event", "fertilizer", "ended"}


def numbers(count: int) -> list[int]:
    """One story in ten is about moments that are over before the next look."""
    short = count // 10
    return [*range(count - short), *range(BLINKS, BLINKS + short)]


def what_was_counted(statistics: str) -> str:
    """A number that is 0 says nothing, and one more kind of help brings one of its own."""
    name, brace, numbers = statistics.partition("{")
    return f"{name}{ {key: value for key, value in literal_eval(brace + numbers).items() if value != 0} }"


def lines(notes: Sequence[Note]) -> list[str]:
    """What is held against the other version."""
    def line(note: Note) -> str:
        return f"{note.time:9.4f}  {note.kind:10} {what_was_counted(note.what) if note.kind in ('counts', 'event') else note.what}"

    begins = next((place for place, note in enumerate(notes) if note.what.startswith(STARTED)), len(notes))
    made_ready = sorted(f"{note.kind:10} {note.what}" for note in notes[:begins])
    if begins == len(notes):
        return made_ready
    ends = len(notes)
    while notes[ends - 1].kind in LAST:
        ends -= 1
    is_on = "、".join(sorted(notes[begins].what.removeprefix(STARTED).removesuffix("。").split("、")))
    return [*made_ready, line(notes[begins]._replace(what=is_on)), *map(line, notes[begins + 1 : ends]), *sorted(map(line, notes[ends:]))]


def play(which: Iterable[int]) -> dict[int, Played]:
    from obsyc.agent.agent_server import AgentServer

    for method in ("register_custom_action", "register_custom_recognition"):
        setattr(AgentServer, method, staticmethod(lambda *_what, **_how: True))
    with stand_ins():
        return {number: play_story(story(number)) for number in which}


def _export(commit: str, to: Path) -> None:
    """The program and its stand-ins as they were at ``commit``, with the stories of this checkout."""
    packed = subprocess.run(["git", "archive", "--format=tar", commit, "src/obsyc", "tests/__init__.py", "tests/assist_stories"],
                            cwd=ROOT, capture_output=True, check=False)
    if packed.returncode:
        sys.exit(f"{commit} cannot be played: {packed.stderr.decode(errors='replace').strip()}")
    with tarfile.open(fileobj=io.BytesIO(packed.stdout)) as files:
        files.extractall(to, filter="data")
    for name in ("chance.py", "screens.py"):
        shutil.copy(ROOT / "tests" / "assist_stories" / name, to / "tests" / "assist_stories" / name)


def _start(root: Path, folder: Path, name: str, count: int, processes: int) -> list[tuple[Path, subprocess.Popen[bytes]]]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))), "OBSYC_ROOT": str(ROOT),
           "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    command = [sys.executable, "-X", "utf8", "-m", "tests.assist_stories", "--stories", str(count), "--part"]
    parts = [folder / f"{name}-{part}" for part in range(processes)]
    return [(file, subprocess.Popen([*command, f"{part}/{processes}", str(file)], cwd=root, env=env)) for part, file in enumerate(parts)]


def _wait(started: list[tuple[Path, subprocess.Popen[bytes]]]) -> dict[int, Played]:
    if any([process.wait() for _, process in started]):
        sys.exit("The stories could not be played to the end: see above.")
    return {number: played for file, _ in started for number, played in pickle.loads(file.read_bytes()).items()}


def against(commit: str, count: int, processes: int) -> int:
    with TemporaryDirectory(prefix="assist-stories-") as folder:
        there = Path(folder) / "there"
        _export(commit, there)
        half = max(1, processes // 2)
        runs = [_start(root, Path(folder), name, count, half) for name, root in (("old", there), ("new", ROOT))]
        old, new = map(_wait, runs)
    apart, compared, asked = [], 0, Counter[str]()
    for number in numbers(count):
        was, now = lines(old[number].notes), lines(new[number].notes)
        compared += len(was)
        asked.update(new[number].asked)
        asked.subtract(old[number].asked)
        if was != now:
            place = next((place for place, (one, other) in enumerate(zip(was, now)) if one != other), min(len(was), len(now)))
            around = slice(max(0, place - 2), place + 3)
            apart.append((number, was[around], now[around]))
    for number, was, now in apart[:5]:
        print(f"\nstory {number}, at {commit}:", *was, "now:", *now, sep="\n  ")
    print(f"\n{count} stories, {compared} lines: {f'{len(apart)} stories differ from {commit}' if apart else f'the same as at {commit}'}")
    if more := {name: by for name, by in asked.items() if by}:
        print(f"Recognisers that were shown more or fewer pictures: {more}")
    return bool(apart)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.assist_stories", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--against", metavar="COMMIT")
    parser.add_argument("--stories", type=int, default=3000)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--show", type=int, metavar="NUMBER")
    parser.add_argument("--part", nargs=2, help=argparse.SUPPRESS)
    asked = parser.parse_args()
    if asked.part:
        part, of = map(int, asked.part[0].split("/"))
        Path(asked.part[1]).write_bytes(pickle.dumps(play(numbers(asked.stories)[part::of])))
        return 0
    if asked.show is not None:
        print(f"on: {', '.join(sorted(story(asked.show).on))}", *lines(play([asked.show])[asked.show].notes), sep="\n")
        return 0
    if not asked.against:
        parser.error("say --against which commit, or --show which story")
    return against(asked.against, asked.stories, asked.processes)


if __name__ == "__main__":
    sys.exit(main())
