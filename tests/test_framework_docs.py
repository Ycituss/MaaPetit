"""The pages on the layered framework name files, classes and functions that exist, and say the same in both languages.

Newcomers follow these names. After a file moved or a table got another name, the old one on a page sends them astray,
and nothing else notices. The same goes for a row that was changed in one language only, for the questions where a new
file goes, which ``AGENTS.md`` and the page on new tasks repeat. (The example there runs in ``test_layers_coverage.py``: this
file needs nothing but pytest.)
"""

import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "docs" / locale / "develop" / f"{page}.md"
         for locale in ("zh-cn", "en-us") for page in ("layered-framework", "cooking-framework", "handbook-tasks")]
CODE = ("src/obsyc", "tests", "client/src", "client/tests", "client/src-tauri", "resource/pipeline", "resource/tasks")
WRITTEN = ("cache/", "config/", "debug/")  # what the program writes on the player's computer


@cache
def tracked() -> tuple[str, ...]:
    return tuple(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
                 .stdout.splitlines())


@cache
def words() -> frozenset[str]:
    """Every name in the code, and the names of the files."""
    found = {Path(name).stem for name in tracked()}
    for name in tracked():
        if name.startswith(CODE) and name.endswith((".py", ".ts", ".tsx", ".rs", ".json")):
            found.update(re.findall(r"[A-Za-z_]\w+", (ROOT / name).read_text(encoding="utf-8", errors="ignore")))
    return frozenset(found)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: f"{page.parts[-3]}/{page.stem}")
def test_a_page_names_what_is_there(page):
    gone = []
    for code in re.findall(r"`([^`\n]+)`", page.read_text(encoding="utf-8")):
        files = re.findall(r"[\w/.-]+\.(?:py|tsx?|rs|json)\b", code)
        for file in files:
            if not file.startswith(WRITTEN) and not any(f"/{name}".endswith(f"/{file}") for name in tracked()):
                gone.append(file)
        if not files and re.fullmatch(r"[A-Za-z_][\w.]*(\(\))?", code):
            gone += [code for part in code.rstrip("()").split(".") if len(part) > 3 and part not in words()]
    assert gone == []


def tables(locale: str, page: str) -> list[list[str]]:
    """The rows of each table on a page, without its head."""
    text = (ROOT / "docs" / locale / "develop" / f"{page}.md").read_text(encoding="utf-8")
    return [table.splitlines()[2:] for table in re.findall(r"(?:^\|.*\n)+", text, re.MULTILINE)]


@pytest.mark.parametrize("page", ["layered-framework", "cooking-framework", "handbook-tasks"])
def test_a_row_names_the_same_in_both_languages(page):
    names = [[sorted(re.findall(r"`([^`]+)`", row)) for table in tables(locale, page) for row in table] for locale in ("zh-cn", "en-us")]
    different = [(chinese, english) for chinese, english in zip(*names) if chinese != english]
    assert (different, len(names[0])) == ([], len(names[1])), "a row was changed, or added, in one language only"


def test_agents_md_asks_the_same_questions_for_a_new_file():
    folders, packages = tables("zh-cn", "layered-framework")[1:3]  # the client's, and the agent's; first is how to take a feature apart
    questions, answers = ([row.split("|")[cell].strip() for row in (*folders, *packages)] for cell in (1, 2))
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    where = [folder for answer in answers for folder in re.findall(r"`[^`]+`", answer)]
    assert [text for text in (*questions, *where) if text not in agents] == []
    assert sorted(questions, key=agents.index) == questions, "in another order the first yes is another one"


@pytest.mark.parametrize("locale", ["zh-cn", "en-us"])
def test_the_page_on_new_tasks_asks_the_same_question_first(locale):
    """Whoever writes a task starts on that page, and not at the list."""
    question, folder = (cell.strip() for cell in tables(locale, "layered-framework")[2][0].split("|")[1:3])
    page = (ROOT / "docs" / locale / "develop" / "custom-agent.md").read_text(encoding="utf-8")
    assert question in page and folder in page
