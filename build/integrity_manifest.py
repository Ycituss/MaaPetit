"""Generate and optionally Ed25519-sign integrity-manifest.json for release packages.

Stdlib-only by design so it runs cleanly inside all three platform packaging scripts.
Implements full-package (Option B) manifest coverage:
- Tier 1 (hashed on every Fast startup/pre-task check): core configs, tasks, options,
  pipelines, platforms, `obsyc` package, shell launchers, `ai/mcp_server.py`, and
  Python startup/path hooks (`python*._pth`, top-level `site-packages/*.pth` / `*customize.py`).
- Tier 2 (size-checked on Fast, full SHA-256 hashed on startup Stage 2, explicit recheck, and log export): every other
  regular shipped file in the release root (including the full embedded `python/`, `obsycfw/`,
  `resource/`, `ai/`, `docs/`, `licenses/`, and root binaries/notices).
- Blacklist: strictly separated into top-level runtime-mutable directories (`config`, `cache`,
  `logs`, `debug`, `debug_exports`, `assets`, `exports`, `screenshots`) and arbitrary-depth runtime artifacts
  (`__pycache__`, `.pdb`; bare `.pyc`/`.pyo` outside `__pycache__` stay tracked), so user/runtime data never triggers false positives
  while subdirectories like `obsyc/config/` cannot hide injected files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

SCHEMA_VERSION = 1
HASH_ALG = "sha256"
DOMAIN_PREFIX = b"obsyc-integrity-manifest-v1\n"
MANIFEST_FILENAME = "integrity-manifest.json"
SIGNATURE_FILENAME = "integrity-manifest.sig"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024

# Runtime-mutable directories at the release root (depth 0 ONLY).
# Verified against storage/src/lib.rs, obsyc-update, obsyc-assets, photoAlbumService,
# and build/installer/obsyc.nsi.
TOP_LEVEL_IGNORED_DIRS = frozenset({
    "config",
    "cache",
    "logs",
    "debug",
    "debug_exports",
    "assets",
    "exports",
    "screenshots",
})

# Runtime-generated directories ignored at any depth.
RECURSIVE_IGNORED_DIRS = frozenset({
    "__pycache__",
})

IGNORED_FILE_NAMES = frozenset({
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
    "Uninstall.exe",
    "changes.json",
    MANIFEST_FILENAME,
    SIGNATURE_FILENAME,
})
IGNORED_SUFFIXES = frozenset({".pdb"})

ROOT_TIER1_FILES = (
    "interface.json",
    "runtime-manifest.json",
    "obsycfw/integrity.json",
    "Obsyc.sh",
    "obsycd.sh",
    "ai/mcp_server.py",
)

SITE_PACKAGES_HOOK_FILES = frozenset({
    "sitecustomize.py",
    "usercustomize.py",
})


def sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


IGNORED_FILE_NAMES_LOWER = frozenset(name.lower() for name in IGNORED_FILE_NAMES)
TOP_LEVEL_IGNORED_DIRS_LOWER = frozenset(d.lower() for d in TOP_LEVEL_IGNORED_DIRS)
RECURSIVE_IGNORED_DIRS_LOWER = frozenset(d.lower() for d in RECURSIVE_IGNORED_DIRS)


def _is_ignored_file(name: str) -> bool:
    lower = name.lower()
    if lower in IGNORED_FILE_NAMES_LOWER:
        return True
    return any(lower.endswith(suffix) for suffix in IGNORED_SUFFIXES)


def _detect_site_packages_dir(root: Path, platform: str) -> str:
    if platform.startswith("windows"):
        return "python/Lib/site-packages"
    lib_dir = root / "python" / "lib"
    if lib_dir.is_dir() and not lib_dir.is_symlink():
        for entry in sorted(lib_dir.iterdir()):
            candidate = entry / "site-packages"
            if candidate.is_dir() and not candidate.is_symlink():
                return candidate.relative_to(root).as_posix()
    return "python/lib/python3.12/site-packages"


def _walk_regular_files(root: Path, rel_dir: str, *, apply_top_level_ignores: bool = False) -> list[Path]:
    base = root if not rel_dir else root / rel_dir
    if not base.is_dir() or base.is_symlink():
        return []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        at_root = apply_top_level_ignores and current == root
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            d_lower = d.lower()
            if d_lower in RECURSIVE_IGNORED_DIRS_LOWER:
                continue
            if at_root and d_lower in TOP_LEVEL_IGNORED_DIRS_LOWER:
                continue
            if (current / d).is_symlink():
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if _is_ignored_file(name):
                continue
            path = current / name
            if path.is_symlink() or not path.is_file():
                continue
            files.append(path)
    return files


def _resolve_relative_symlink_target(root: Path, link_path: Path) -> str:
    raw_target = os.readlink(link_path)
    target_posix = raw_target.replace("\\", "/")
    rel_link = link_path.relative_to(root)
    if (
        not target_posix
        or "\x00" in target_posix
        or os.path.isabs(raw_target)
        or target_posix.startswith("/")
        or (len(target_posix) >= 2 and target_posix[1] == ":")
    ):
        raise ValueError(
            f"Symlink {rel_link.as_posix()!r} points to unsafe/absolute target {raw_target!r}"
        )
    depth = len(rel_link.parent.parts)
    for part in target_posix.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                raise ValueError(
                    f"Symlink {rel_link.as_posix()!r} escapes release root ({raw_target!r})"
                )
        else:
            depth += 1
    resolved = (link_path.parent / raw_target).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Symlink {rel_link.as_posix()!r} escapes release root ({raw_target!r})"
        ) from exc
    if not resolved.exists():
        raise ValueError(
            f"Symlink {rel_link.as_posix()!r} points to missing target ({raw_target!r})"
        )
    return target_posix


def _walk_symlinks(root: Path) -> dict[str, str]:
    symlinks: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        at_root = current == root
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            d_lower = d.lower()
            if d_lower in RECURSIVE_IGNORED_DIRS_LOWER:
                continue
            if at_root and d_lower in TOP_LEVEL_IGNORED_DIRS_LOWER:
                continue
            dir_path = current / d
            if dir_path.is_symlink():
                rel = dir_path.relative_to(root).as_posix()
                symlinks[rel] = _resolve_relative_symlink_target(root, dir_path)
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if _is_ignored_file(name):
                continue
            path = current / name
            if path.is_symlink():
                rel = path.relative_to(root).as_posix()
                symlinks[rel] = _resolve_relative_symlink_target(root, path)
    return dict(sorted(symlinks.items()))


def _validate_strict_manifest(
    *,
    platform: str,
    site_packages: str,
    tier1: Mapping[str, object],
    tier2: Mapping[str, object],
) -> None:
    missing_reasons: list[str] = []
    if "interface.json" not in tier1:
        missing_reasons.append("missing required Tier 1 file 'interface.json'")
    obsyc_prefix = f"{site_packages}/obsyc/"
    if not any(rel.startswith(obsyc_prefix) for rel in tier1):
        missing_reasons.append(f"no files found under '{obsyc_prefix}'")
    for req_dir in ("tasks/", "options/", "resource/pipeline/"):
        if not any(rel.startswith(req_dir) for rel in tier1):
            missing_reasons.append(f"no files found under '{req_dir}'")
    if platform.startswith("windows") and "Obsyc.exe" not in tier2:
        missing_reasons.append("missing required Windows executable 'Obsyc.exe' in tier2")
    elif platform.startswith("linux") and "Obsyc" not in tier2:
        missing_reasons.append("missing required Linux executable 'Obsyc' in tier2")
    # Note: on macOS, Contents/MacOS/Obsyc sits outside Contents/Resources/runtime
    # and is sealed by Apple bundle codesign + notarization instead of this manifest.
    if missing_reasons:
        raise ValueError(
            "Refusing to build incomplete integrity manifest: " + "; ".join(missing_reasons)
        )


def _validate_rel_path(rel: str) -> None:
    if (
        not rel
        or "\x00" in rel
        or "\\" in rel
        or ":" in rel
        or rel.startswith("/")
        or rel.endswith("/")
        or "//" in rel
    ):
        raise ValueError(f"Invalid manifest relative path: {rel!r}")
    for part in rel.split("/"):
        if part in ("", ".", ".."):
            raise ValueError(f"Invalid manifest relative path component in {rel!r}")


def _assert_no_case_collisions(paths: list[str], context: str) -> None:
    seen: dict[str, str] = {}
    for rel in paths:
        key = rel.lower()
        prev = seen.get(key)
        if prev is not None and prev != rel:
            raise ValueError(f"Case-insensitive path collision in {context}: {prev!r} vs {rel!r}")
        seen[key] = rel


def build_manifest(
    root: Path,
    *,
    platform: str,
    version: str,
    client_version: str,
    commit: str,
    strict: bool = True,
) -> dict[str, Any]:
    root = root.resolve()
    site_packages = _detect_site_packages_dir(root, platform)
    obsyc_pkg = f"{site_packages}/obsyc"

    tier1_dirs = (
        "tasks",
        "options",
        "resource/pipeline",
        "resource/platforms",
        obsyc_pkg,
    )

    watched_dirs = [
        {"dir": "tasks", "extensions": ["json", "jsonc"], "recursive": True},
        {"dir": "options", "extensions": ["json", "jsonc"], "recursive": True},
        {"dir": "resource/pipeline", "extensions": ["json", "jsonc"], "recursive": True},
        {"dir": "resource/platforms", "extensions": ["json", "jsonc"], "recursive": True},
        {
            "dir": obsyc_pkg,
            "extensions": ["py", "pyc", "pyo", "json", "pyd", "so", "dylib"],
            "recursive": True,
        },
        {
            "dir": site_packages,
            "extensions": ["pth", "pyc", "pyo"],
            "filenames": sorted(SITE_PACKAGES_HOOK_FILES),
            "recursive": False,
        },
        {
            "dir": "python",
            "extensions": ["py", "pyc", "pyo", "pyd", "so", "dylib", "pth", "_pth"],
            "filenames": sorted(SITE_PACKAGES_HOOK_FILES | {"obsyc"}),
            "recursive": False,
        },
        {
            "dir": "dist",
            "extensions": ["html", "htm", "xhtml", "xml", "js", "mjs", "cjs", "css", "wasm", "json", "svg"],
            "recursive": True,
        },
    ]
    lib_version_dir = site_packages.rsplit("/", 1)[0]
    if lib_version_dir != "python":
        watched_dirs.append(
            {
                "dir": lib_version_dir,
                "extensions": ["py", "pyc", "pyo", "pyd", "so", "dylib", "pth"],
                "filenames": sorted(SITE_PACKAGES_HOOK_FILES),
                "recursive": False,
            }
        )

    tier1_paths: dict[str, Path] = {}
    for rel in ROOT_TIER1_FILES:
        candidate = root / rel
        if candidate.is_file() and not candidate.is_symlink():
            tier1_paths[rel] = candidate

    # Windows embedded Python `python312._pth` controls sys.path; guard it in Tier 1.
    python_dir = root / "python"
    if python_dir.is_dir() and not python_dir.is_symlink():
        for entry in sorted(python_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.name.lower().endswith("._pth"):
                rel = entry.relative_to(root).as_posix()
                tier1_paths[rel] = entry

    # Any shipped top-level .pth or *customize.py in site-packages belongs in Tier 1.
    site_packages_dir = root / site_packages
    if site_packages_dir.is_dir() and not site_packages_dir.is_symlink():
        for entry in sorted(site_packages_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            lower = entry.name.lower()
            if lower.endswith(".pth") or lower in SITE_PACKAGES_HOOK_FILES:
                rel = entry.relative_to(root).as_posix()
                tier1_paths[rel] = entry

    for rel_dir in tier1_dirs:
        walked = _walk_regular_files(root, rel_dir)
        rel_list: list[str] = []
        for path in walked:
            rel = path.relative_to(root).as_posix()
            rel_list.append(rel)
            tier1_paths[rel] = path
        _assert_no_case_collisions(rel_list, rel_dir)

    # Option B: every remaining non-ignored regular file in the release root enters Tier 2.
    tier2_paths: dict[str, Path] = {}
    all_shipped_rels: list[str] = []
    for path in _walk_regular_files(root, "", apply_top_level_ignores=True):
        rel = path.relative_to(root).as_posix()
        all_shipped_rels.append(rel)
        if rel not in tier1_paths:
            tier2_paths[rel] = path
    _assert_no_case_collisions(all_shipped_rels, "release root")

    tier1: dict[str, dict[str, int | str]] = {}
    for rel in sorted(tier1_paths):
        size, digest = sha256_file(tier1_paths[rel])
        tier1[rel] = {"size": size, "sha256": digest}

    tier2: dict[str, dict[str, int | str]] = {}
    for rel in sorted(tier2_paths):
        size, digest = sha256_file(tier2_paths[rel])
        tier2[rel] = {"size": size, "sha256": digest}

    symlinks = _walk_symlinks(root)
    for rel in (*tier1.keys(), *tier2.keys(), *symlinks.keys()):
        _validate_rel_path(rel)
    for watched in watched_dirs:
        _validate_rel_path(str(watched["dir"]))
    _assert_no_case_collisions(all_shipped_rels + list(symlinks.keys()), "release root + symlinks")

    if strict:
        _validate_strict_manifest(
            platform=platform,
            site_packages=site_packages,
            tier1=tier1,
            tier2=tier2,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "client_version": client_version,
        "commit": commit,
        "platform": platform,
        "hash_alg": HASH_ALG,
        "watched_dirs": watched_dirs,
        "tier1": tier1,
        "tier2": tier2,
        "symlinks": symlinks,
    }


def _is_openssl3(binary: str) -> bool:
    try:
        proc = subprocess.run(
            [binary, "version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    out = proc.stdout.strip()
    match = re.match(r"^OpenSSL\s+(\d+)\.", out)
    return bool(match and int(match.group(1)) >= 3)


def resolve_openssl3() -> str | None:
    """Locate an OpenSSL 3.x binary (Apple /usr/bin/openssl is LibreSSL and lacks pkeyutl -rawin)."""
    candidates: list[str] = []
    env_bin = os.environ.get("OPENSSL_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)

    candidates.extend([
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/usr/local/opt/openssl@3/bin/openssl",
        r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe",
        r"C:\Program Files\Git\usr\bin\openssl.exe",
        r"C:\Program Files\Git\mingw64\bin\openssl.exe",
    ])

    which_bin = shutil.which("openssl")
    if which_bin:
        candidates.append(which_bin)

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        resolved = candidate if Path(candidate).is_file() else shutil.which(candidate)
        if resolved and _is_openssl3(resolved):
            return resolved
    return None


@contextmanager
def _temp_pem_key(key_pem: str, *, prefix: str) -> Generator[tuple[Path, Path]]:
    """Write a PEM private key to a mode-0600 temp file and zero/unlink it on exit."""
    pem_bytes = key_pem.strip().encode("utf-8") + b"\n"
    with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
        tmp = Path(tmpdir)
        key_path = tmp / "key.pem"
        try:
            open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            fd = os.open(key_path, open_flags, 0o600)
            with os.fdopen(fd, "wb") as key_file:
                key_file.write(pem_bytes)
            if os.name == "posix":
                os.chmod(key_path, stat.S_IRUSR | stat.S_IWUSR)
            yield tmp, key_path
        finally:
            if key_path.exists():
                try:
                    key_path.write_bytes(b"\x00" * len(pem_bytes))
                except OSError:
                    pass
                try:
                    key_path.unlink()
                except OSError:
                    pass


def sign_manifest_bytes(
    manifest_bytes: bytes,
    key_pem: str,
    *,
    openssl_bin: str | None = None,
) -> bytes:
    """Sign `DOMAIN_PREFIX + manifest_bytes` with an Ed25519 PEM private key via OpenSSL 3."""
    binary = openssl_bin or resolve_openssl3()
    if not binary:
        raise RuntimeError(
            "OpenSSL 3.x is required for Ed25519 signing (Apple LibreSSL does not support pkeyutl -rawin). "
            "Install OpenSSL 3 or set OPENSSL_BIN."
        )

    with _temp_pem_key(key_pem, prefix="obsyc-sign-") as (tmp, key_path):
        payload_path = tmp / "payload.bin"
        sig_path = tmp / "manifest.sig"
        payload_path.write_bytes(DOMAIN_PREFIX + manifest_bytes)
        proc = subprocess.run(
            [
                binary,
                "pkeyutl",
                "-sign",
                "-inkey",
                str(key_path),
                "-rawin",
                "-in",
                str(payload_path),
                "-out",
                str(sig_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"OpenSSL Ed25519 signing failed (exit {proc.returncode}): {stderr}")

        sig_bytes = sig_path.read_bytes()
        if len(sig_bytes) != 64:
            raise RuntimeError(f"Expected 64-byte Ed25519 signature, got {len(sig_bytes)} bytes")
        return sig_bytes


ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
DEFAULT_INTEGRITY_RS = (
    Path(__file__).resolve().parent.parent
    / "client"
    / "src-tauri"
    / "crates"
    / "obsyc-core"
    / "src"
    / "integrity.rs"
)


def _parse_rust_u8(token: str) -> int:
    cleaned = (token[:-2] if token.endswith("u8") else token).replace("_", "")
    base = 0 if cleaned.lower().startswith(("0x", "0o", "0b")) else 10
    val = int(cleaned, base)
    if not 0 <= val <= 255:
        raise RuntimeError(f"Out-of-range byte {val} in OFFICIAL_PUBLIC_KEY")
    return val


def parse_embedded_public_key(rust_file: Path = DEFAULT_INTEGRITY_RS) -> bytes:
    """Parse `OFFICIAL_PUBLIC_KEY: [u8; 32]` from Rust source."""
    text = rust_file.read_text(encoding="utf-8")
    match = re.search(
        r"const\s+OFFICIAL_PUBLIC_KEY\s*:\s*\[u8;\s*32\]\s*=\s*\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if not match:
        raise RuntimeError(f"Could not locate OFFICIAL_PUBLIC_KEY in {rust_file}")
    body = re.sub(r"/\*.*?\*/", "", match.group(1), flags=re.DOTALL)
    body = re.sub(r"//[^\n]*", "", body).strip()
    repeat_match = re.fullmatch(r"(0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|[0-9_]+)(?:_*u8)?\s*;\s*32", body)
    if repeat_match:
        return bytes([_parse_rust_u8(repeat_match.group(1))]) * 32
    tokens = [tok.strip() for tok in body.split(",") if tok.strip()]
    if len(tokens) != 32:
        raise RuntimeError(
            f"Expected 32 bytes in OFFICIAL_PUBLIC_KEY in {rust_file}, found {len(tokens)}"
        )
    return bytes(_parse_rust_u8(tok) for tok in tokens)


def derive_ed25519_public_key(
    key_pem: str,
    *,
    openssl_bin: str | None = None,
) -> bytes:
    """Derive the raw 32-byte Ed25519 public key from a private key PEM via OpenSSL 3."""
    binary = openssl_bin or resolve_openssl3()
    if not binary:
        raise RuntimeError(
            "OpenSSL 3.x is required to derive the Ed25519 public key. "
            "Install OpenSSL 3 or set OPENSSL_BIN."
        )
    with _temp_pem_key(key_pem, prefix="obsyc-pub-") as (tmp, key_path):
        pub_path = tmp / "pub.der"
        proc = subprocess.run(
            [binary, "pkey", "-in", str(key_path), "-pubout", "-outform", "DER", "-out", str(pub_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"OpenSSL public key derivation failed (exit {proc.returncode}): {stderr}")
        der = pub_path.read_bytes()
        if len(der) != 44 or not der.startswith(ED25519_SPKI_PREFIX):
            raise RuntimeError(
                f"Expected 44-byte Ed25519 SPKI DER public key, got {len(der)} bytes"
            )
        return der[-32:]


def verify_signing_key_matches_embedded(
    key_pem: str,
    *,
    integrity_rs_path: Path | None = None,
    openssl_bin: str | None = None,
) -> None:
    """Fail closed if OFFICIAL_PUBLIC_KEY is all-zero or does not match the signing private key."""
    rust_file = integrity_rs_path or DEFAULT_INTEGRITY_RS
    embedded = parse_embedded_public_key(rust_file)
    if embedded == bytes(32):
        raise RuntimeError(
            f"Refusing to sign release while OFFICIAL_PUBLIC_KEY in {rust_file} is the all-zero placeholder."
        )
    derived = derive_ed25519_public_key(key_pem, openssl_bin=openssl_bin)
    if derived != embedded:
        raise RuntimeError(
            f"Signing key public key ({derived.hex()[:16]}...) does not match "
            f"OFFICIAL_PUBLIC_KEY ({embedded.hex()[:16]}...) in {rust_file}."
        )


def assert_archive_covers_manifest(
    manifest_path: Path,
    archive_rel_paths: Iterable[str],
) -> None:
    """Assert that every manifest entry (and manifest/sig files) is present in the release archive."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: set[str] = {MANIFEST_FILENAME}
    expected.update(manifest.get("tier1", {}).keys())
    expected.update(manifest.get("tier2", {}).keys())
    expected.update(manifest.get("symlinks", {}).keys())
    if (manifest_path.parent / SIGNATURE_FILENAME).is_file():
        expected.add(SIGNATURE_FILENAME)
    archived = {rel.replace("\\", "/") for rel in archive_rel_paths}
    missing = sorted(expected - archived)
    if missing:
        sample = ", ".join(missing[:8])
        suffix = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise RuntimeError(
            f"Release archive is missing {len(missing)} manifest-tracked file(s): {sample}{suffix}"
        )


def resolve_git_commit(repo_root: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    env_sha = os.environ.get("GITHUB_SHA", "").strip()
    if env_sha:
        return env_sha[:12]
    return "unknown"


def generate_and_sign(
    root: Path,
    *,
    platform: str,
    version: str,
    client_version: str,
    commit: str | None = None,
    signing_key_pem: str | None = None,
    require_signature: bool | None = None,
    strict: bool = True,
    verify_embedded_pubkey: bool = True,
    integrity_rs_path: Path | None = None,
) -> tuple[Path, Path | None]:
    """Generate integrity-manifest.json and optionally sign integrity-manifest.sig."""
    root = root.resolve()
    manifest = build_manifest(
        root,
        platform=platform,
        version=version,
        client_version=client_version,
        commit=commit or resolve_git_commit(Path(__file__).resolve().parent.parent),
        strict=strict,
    )
    manifest_bytes = (
        json.dumps(manifest, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise RuntimeError(
            f"Generated {MANIFEST_FILENAME} is {len(manifest_bytes)} bytes, "
            f"exceeding the {MAX_MANIFEST_BYTES}-byte runtime limit."
        )

    manifest_path = root / MANIFEST_FILENAME
    manifest_path.write_bytes(manifest_bytes)

    key = signing_key_pem if signing_key_pem is not None else os.environ.get("INTEGRITY_SIGNING_KEY", "")
    must_sign = (
        require_signature
        if require_signature is not None
        else os.environ.get("OBSYC_REQUIRE_INTEGRITY_SIGNATURE", "").strip().lower() in ("1", "true", "yes")
    )
    sig_path = root / SIGNATURE_FILENAME
    if key and key.strip():
        if verify_embedded_pubkey:
            verify_signing_key_matches_embedded(key, integrity_rs_path=integrity_rs_path)
        sig_bytes = sign_manifest_bytes(manifest_bytes, key)
        sig_path.write_bytes(sig_bytes)
        print(
            f"Integrity manifest signed ({len(manifest['tier1'])} tier1, "
            f"{len(manifest['tier2'])} tier2, {len(manifest_bytes)} bytes) -> {manifest_path.name}"
        )
        return manifest_path, sig_path

    if sig_path.exists():
        sig_path.unlink()
    if must_sign:
        raise RuntimeError("INTEGRITY_SIGNING_KEY is required but not set.")
    print(
        f"Warning: INTEGRITY_SIGNING_KEY not set; wrote unsigned {MANIFEST_FILENAME} "
        f"({len(manifest['tier1'])} tier1, {len(manifest['tier2'])} tier2, {len(manifest_bytes)} bytes)."
    )
    return manifest_path, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and sign Obsyc integrity manifest")
    parser.add_argument("--root", type=Path, required=True, help="Release runtime root directory")
    parser.add_argument("--platform", required=True, help="Target platform (e.g. windows-x86_64)")
    parser.add_argument("--version", required=True, help="Project version")
    parser.add_argument("--client-version", required=True, help="Client version")
    parser.add_argument("--commit", default="", help="Git commit SHA")
    parser.add_argument("--require-signature", action="store_true", help="Fail if signing key is missing")
    parser.add_argument("--no-strict", action="store_true", help="Allow incomplete staging directories")
    args = parser.parse_args()

    generate_and_sign(
        args.root,
        platform=args.platform,
        version=args.version,
        client_version=args.client_version,
        commit=args.commit or None,
        require_signature=args.require_signature or None,
        strict=not args.no_strict,
    )


if __name__ == "__main__":
    main()
