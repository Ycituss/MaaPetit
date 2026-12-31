"""A file that two languages read has to start the tests of both.

CI runs the tests of a language only when something in its filter changed (``ci.yml``), so what its code and its tests read
from elsewhere belongs in there too. Without that a change to such a file breaks them unseen, and the next one to touch
the language finds them broken. CI runs this on every change (``preflight``).
"""

from collections.abc import Iterator
from functools import cache
from pathlib import Path
import posixpath
import re
import subprocess

import pytest

import release

ROOT = Path(__file__).resolve().parents[1]
# Not worth a run of their own: they change all the time, and what is read of them hardly ever does.
LATER = {"client": {"CHANGELOG.md"}, "python": {"client/src/i18n/locales/**"}}


@cache
def tracked() -> tuple[str, ...]:
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    return tuple(listed.stdout.split("\0")[:-1])


@cache
def meant(*paths: str) -> list[str]:
    """The files the first of these paths stands for that there is: a file, a folder, or a name with something left open."""
    for path in paths:
        parts = re.split(r"\$?\{.*?\}|\*", posixpath.normpath(path))
        if parts[0] in ("", ".", "client/"):
            continue  # anything at all, the repository, or whatever of the client
        found = [file for file in tracked() if re.fullmatch("[^/]*".join(map(re.escape, parts)) + "(/.*)?", file)]
        if found:
            return found
    return []


def named(file: str, text: str) -> Iterator[list[str]]:
    """The files a source file names in its code, wherever they are."""
    folder = posixpath.dirname(file)
    if file.endswith((".ts", ".tsx")):
        # From the file, or from ``client``, where the tests run
        for path in re.findall(r"""['"`](\.\./[^'"`\n]+)""", text):
            yield meant(f"{folder}/{path}", f"client/{path}")
        for path in re.findall(r"""['"]@resource-data/([^'"\n]+)""", text):
            yield meant(f"resource/data/{path}")
    elif file.endswith(".rs"):
        crate = file.split("/src/")[0].split("/tests/")[0]
        for path in re.findall(r'include_(?:str|bytes)!\(\s*"([^"]+)"', text):
            yield meant(f"{folder}/{path}")
        for path in re.findall(r'"/?(\.\./[^"\n]+)"', text):
            yield meant(f"{crate}/{path}")
    else:
        here = r"ROOT|parents\[1\]" if file.startswith("tests/") else "root"  # in a test ``root`` is a folder of its own
        for path in re.findall(rf'\b(?:{here}) / f?"(client/[^"\n]*)', re.sub(r'" / f?"', "/", text)):
            yield meant(path)


SOURCES = {
    "python": r"(src/obsyc|tests)/.*\.py",
    "client": r"client/(src|tests)/.*\.tsx?",
    "rust": r"client/src-tauri/.*\.rs",
}


def matches(pattern: str, path: str) -> bool:
    """As ``paths-filter`` has it: ``**`` is any number of folders, ``*`` stays in one."""
    parts = {"**/": "(.*/)?", "**": ".*", "*": "[^/]*"}
    return bool(re.fullmatch("".join(parts.get(part) or re.escape(part) for part in re.split(r"(\*\*/|\*\*|\*)", pattern)), path))


@pytest.mark.parametrize("job", SOURCES)
def test_a_job_runs_when_a_file_changes_that_its_code_reads(job):
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    filters = workflow.split("filters: |", 1)[1]
    # What runs on every change needs no filter. A small test of files that change all the time belongs there.
    [always] = re.findall(r"pytest (tests/test_ci_filters\.py.*)", workflow)
    listed = re.search(rf"^ +{job}:\n((?: +- '.*'\n)+)", filters, re.MULTILINE)
    patterns = re.findall(r"- '(.*)'", listed[1])
    missed = {}
    for file in (file for file in tracked() if re.fullmatch(SOURCES[job], file) and file not in always.split()):
        for path in sum(named(file, (ROOT / file).read_text(encoding="utf-8")), []):
            if not any(matches(pattern, path) for pattern in (*patterns, *LATER.get(job, ()))):
                missed.setdefault(path, file)
    assert missed == {}, f"add each to the filter ``{job}`` in .github/workflows/ci.yml; after the colon stands a file that reads it"


def test_what_is_built_into_the_client_is_known_to_the_release():
    built_in = set()
    for file in tracked():
        if re.fullmatch(r"client/src/.*\.tsx?|client/src-tauri/(crates/.*/)?src/.*\.rs", file):
            text = (ROOT / file).read_text(encoding="utf-8").split("#[cfg(test)]\nmod ")[0]
            built_in.update(path for paths in named(file, text) for path in paths if not path.startswith(("client/", "tests/")))
    workflow = (ROOT / ".github/workflows/build-windows.yml").read_text(encoding="utf-8")
    [key] = re.findall(r"key: client-prebuilt-.*hashFiles\((.*?)\)", workflow)
    listed = {"CLIENT_EMBEDDED_INPUTS in scripts/release.py": set(release.CLIENT_EMBEDDED_INPUTS),
              "the client-prebuilt key in .github/workflows/build-windows.yml": set(re.findall(r"'([^']+)'", key))}
    missing = {where: built_in - files for where, files in listed.items() if built_in - files}
    assert missing == {}, "a release would go out with the old client: add what is missing"
    assert set(release.CLIENT_EMBEDDED_INPUTS) <= built_in, "no longer built into the client"
