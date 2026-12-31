"""Build file-level Windows update packages from verified release archives."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any
import zipfile

HISTORY_LIMIT = 10
PROTECTED = {"config", "cache", "logs", "debug", "debug_exports", "screenshots", ".git", ".build", "artifacts"}
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")


@dataclass(frozen=True, order=True)
class _SemVerPart:
    is_str: bool
    num: int = 0
    text: str = ""


SemVerKey = tuple[tuple[int, int, int], int, tuple[_SemVerPart, ...]]


def parse_semver_key(version: str) -> SemVerKey | None:
    """Return a SemVer 2.0.0 ordering key where 0.1.16 < 0.1.17-beta.1 < 0.1.17-beta.2 < 0.1.17."""
    match = _VERSION_RE.fullmatch(version)
    if match is None:
        return None
    core = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    prerelease = match.group(4)
    if not prerelease:
        return (core, 1, ())
    parts = tuple(
        _SemVerPart(False, num=int(part)) if part.isdigit() else _SemVerPart(True, text=part)
        for part in prerelease.split(".")
    )
    return (core, 0, parts)


def checked_path(name: str) -> str:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or any(part in {".", "..", ""} for part in name.split("/"))
            or "\\" in name or ":" in name or name.rstrip(". ") != name
            or path.parts[0].lower() in PROTECTED):
        raise ValueError(f"Invalid runtime file path: {name}")
    return name


def archive_files(path: Path) -> dict[str, str]:
    files = {}
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = checked_path(member.filename)
            if name.lower() in seen or name == "changes.json":
                raise ValueError(f"Duplicate or reserved runtime file: {name}")
            seen.add(name.lower())
            with archive.open(member) as stream:
                digest = hashlib.sha256()
                while chunk := stream.read(65536):
                    digest.update(chunk)
                files[name] = digest.hexdigest()
    if "interface.json" not in files or "Obsyc.exe" not in files:
        raise ValueError("Archive is not a Obsyc Windows runtime")
    return dict(sorted(files.items()))


def validate_snapshot(snapshot):
    if not isinstance(snapshot, dict) or parse_semver_key(snapshot.get("version", "")) is None:
        raise ValueError("Invalid baseline version")
    files = snapshot.get("files")
    if not isinstance(files, dict) or not {"interface.json", "Obsyc.exe"} <= files.keys():
        raise ValueError("Invalid baseline files")
    seen = set()
    for name, checksum in files.items():
        checked_path(name)
        if name.lower() in seen or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid baseline file hash")
        seen.add(name.lower())
    return {"version": snapshot["version"], "files": files}


def build_updates(runtime: Path, version: str, baselines: list[dict[str, Any]], output: Path) -> list[Path]:
    current = {"version": version, "files": archive_files(runtime)}
    baselines = [validate_snapshot(item) for item in baselines[:HISTORY_LIMIT]]
    patches = []
    with zipfile.ZipFile(runtime) as archive:
        for baseline in baselines:
            before, after = baseline["files"], current["files"]
            added = sorted(after.keys() - before.keys())
            deleted = sorted(before.keys() - after.keys())
            modified = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
            changes = {
                "obsyc_patch": 1, "from_version": baseline["version"], "to_version": version,
                "added": added, "modified": modified, "deleted": deleted,
                "base_files": before, "target_files": after,
            }
            path = output / f"Obsyc-v{version}-from-v{baseline['version']}.patch.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as patch:
                patch.writestr("changes.json", json.dumps(changes, ensure_ascii=False, separators=(",", ":")))
                for name in sorted(added + modified):
                    # ZipFile updates header offsets on the supplied ZipInfo.
                    # Keep the source archive intact for other baseline patches.
                    patch.writestr(copy(archive.getinfo(name)), archive.read(name))
            if path.stat().st_size >= runtime.stat().st_size:
                path.unlink()
                continue
            print(f"Incremental {baseline['version']} -> {version}: {path.stat().st_size / 1024**2:.2f} MiB "
                  f"({len(added)} added, {len(modified)} modified, {len(deleted)} deleted)", flush=True)
            patches.append(path)
    manifest = output / f"Obsyc-v{version}-update.json"
    manifest.write_text(json.dumps({"schema_version": 1, **current, "baselines": baselines},
                                   ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return [manifest, *patches]
