"""Prepare and verify a pinned Windows x64 runtime; package source and binaries.

Requires Python 3.11+ on the build host. Uses only the standard library.
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import tempfile
import tomllib
import urllib.request
import uuid
import zipfile
from typing import Literal, NamedTuple

from changelog_fragments import validate_fragments

ROOT = Path(__file__).resolve().parents[1]
_BUILD_DIR = str(ROOT / "build")
if _BUILD_DIR not in sys.path:
    sys.path.append(_BUILD_DIR)
import integrity_manifest as gim

USER_DATA_DIRS = gim.TOP_LEVEL_IGNORED_DIRS_LOWER
CACHE = ROOT / ".build" / "downloads"
SOURCE_DIRS = ("src", "ai", "client", "resource", "tasks", "options", "docs", "build", "scripts", "tests", "licenses", "changelog.d", ".github")
SOURCE_FILES = ("interface.json", ".gitignore", ".gitattributes", ".node-version",
                ".python-version", "rust-toolchain.toml", "pyproject.toml", "uv.lock",
                "AGENTS.md", "DESIGN.md", "requirements.macos.txt", "requirements.macos.lock",
                "README.md", "README.en.md", "CHANGELOG.md",
                "THIRD_PARTY_NOTICES.md", "LICENSE", "LICENSE.md")
RUNTIME_DIRS = ("ai", "resource", "tasks", "options")
UPGRADE_STASH_PREFIX = ".obsyc-upgrade-old"
FORBIDDEN_MANAGED_DIRS = USER_DATA_DIRS | {"dist"}
GENERATED_DIRS = {"node_modules", "target", "dist", "__pycache__", ".git", "schemas", ".cloudflare", ".wrangler"}
GENERATED_SUFFIXES = {".pyc", ".pyo", ".pdb"}
LOCAL_HELPER_PATTERNS = (
    "AGENTS*.md", "CLAUDE*.md", "GEMINI*.md", "SKILL.md",
    ".agents", ".codex", ".claude", ".gemini", ".cursor", ".windsurf",
    ".opencode", ".continue", ".cline", ".roo", ".kilocode", ".aider*",
    ".cursorrules", ".cursorignore", ".clinerules", ".windsurfrules",
    ".roorules", ".roomodes", ".mcp.json", ".local",
)
LOCAL_GITHUB_HELPERS = {"copilot-instructions.md", "instructions", "prompts", "agents"}


def is_local_helper(path: Path, *, root: Path | None = None) -> bool:
    # Archives may be built from an extracted source tree without Git metadata.
    parts = path.relative_to(root or ROOT).parts
    # ai/ is the published standard for users' own AI tools, not personal material.
    if parts[:1] == ("ai",):
        return False
    # Root AGENTS.md is the repository's shared public development guide.
    if parts == ("AGENTS.md",):
        return False
    return (any(fnmatchcase(part, pattern) for part in parts for pattern in LOCAL_HELPER_PATTERNS)
            or (len(parts) >= 2 and parts[0] == ".github" and parts[1] in LOCAL_GITHUB_HELPERS))


def runtime_ignored(directory: str, names: list[str]) -> list[str]:
    return [name for name in names
            if name == "__pycache__" or name.endswith(".pyc")
            or is_local_helper(Path(directory) / name)]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files():
    if (ROOT / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
             "--", *SOURCE_FILES, *SOURCE_DIRS],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            seen = set()
            for entry in sorted(result.stdout.decode("utf-8").split("\0")):
                if not entry:
                    continue
                path = ROOT / entry
                if (path not in seen and path.is_file()
                        and not any(part in GENERATED_DIRS for part in path.relative_to(ROOT).parts)
                        and path.suffix not in GENERATED_SUFFIXES
                        and not path.name.startswith((".env", ".dev.vars"))
                        and not is_local_helper(path)):
                    seen.add(path)
                    yield path
            return
    for name in SOURCE_FILES:
        path = ROOT / name
        if path.is_file() and not is_local_helper(path):
            yield path
    for name in SOURCE_DIRS:
        directory = ROOT / name
        if not directory.is_dir():
            continue
        # Prune generated directories before descending (Cargo targets can be huge).
        for current, dirs, files in os.walk(directory):
            dirs[:] = sorted(d for d in dirs
                             if d not in GENERATED_DIRS and not is_local_helper(Path(current) / d))
            for filename in sorted(files):
                path = Path(current) / filename
                if (path.suffix not in GENERATED_SUFFIXES
                        and not filename.startswith((".env", ".dev.vars"))
                        and not is_local_helper(path)):
                    yield path


def pinned_python_version() -> str:
    return (ROOT / ".python-version").read_text(encoding="utf-8").strip()


def locked_obsycfw_version() -> str:
    """Version of the locally rebuilt ObsycFramework SDK."""
    return "5.14.2"


def install_obsyc_binding_pack(site_packages: Path) -> None:
    """Install the ObsycFramework Python binding pack hosted on ObsycAssets."""
    artifact = {
        "name": "obsycfw-python-5.14.2-winx64.zip",
        "url": "https://github.com/Ycituss/ObsycAssets/releases/download/resource-packs/obsycfw-python-5.14.2-winx64.zip",
        "sha256": "04cc3c5e9aad584e9e1402b2559a045d547d38899c07e3d219c04572348cd9ee",
    }
    with zipfile.ZipFile(download(artifact)) as archive:
        for member in archive.infolist():
            extract_member(archive, member, site_packages, member.filename)
    # The binding pack's __init__.py files only look inside <package>/bin;
    # portable packages keep native libraries in <root>/obsycfw. Use the
    # project's entrypoints so importing obsyc.agent resolves the real library
    # directory before OBSYCFW_BINARY_PATH is set.
    for rel in ("obsyc/__init__.py", "obsyc/agent/__init__.py"):
        shutil.copy2(ROOT / "src" / rel, site_packages / rel)


def verify_source():
    if uv := shutil.which("uv"):
        result = subprocess.run([uv, "lock", "--check", "--offline", "--no-cache"], cwd=ROOT)
        if result.returncode:
            raise ValueError("uv.lock is out of sync with pyproject.toml; run `uv lock`")
    verify_client_versions(ROOT)
    for model in read_json(ROOT / "build/resource-models.lock.json")["files"]:
        path = ROOT / model["path"]
        if path.stat().st_size != model["size"] or sha256(path) != model["sha256"]:
            raise ValueError(f"Resource model changed: {model['path']}")
    interface = read_json(ROOT / "interface.json")
    for imported in interface.get("import", []):
        if not (ROOT / imported).is_file():
            raise ValueError(f"Missing interface import: {imported}")
    for lang, lang_path in interface.get("languages", {}).items():
        if not (ROOT / lang_path).is_file():
            raise ValueError(f"Missing interface language file [{lang}]: {lang_path}")
    validate_fragments(ROOT)
    files = list(source_files())
    for path in files:
        # TypeScript config files use JSONC and are checked by the frontend build.
        if path.suffix == ".json" and not path.name.startswith("tsconfig"):
            read_json(path)
        elif path.suffix == ".py":
            compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        if path.stat().st_size >= 100 * 1024 * 1024:
            raise ValueError(f"Source file exceeds GitHub's 100 MiB limit: {path}")
    size = sum(path.stat().st_size for path in files)
    print(f"Source verified: {len(files)} files, {size / 1024**2:.1f} MiB. Resource model hashes verified.", flush=True)
    return files


def download(artifact: dict[str, str]) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / artifact["name"]
    if path.is_file() and sha256(path) == artifact["sha256"]:
        return path
    temporary = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            print(f"Downloading {artifact['name']}", flush=True)
            request = urllib.request.Request(artifact["url"], headers={"User-Agent": "Obsyc-build"})
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if sha256(temporary) != artifact["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {artifact['name']}")
            temporary.replace(path)
            return path
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Unreachable")


def extract_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo, destination: Path, relative: str):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe archive path: {relative}")
    target = destination.joinpath(*path.parts).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError(f"Unsafe archive path: {relative}")
    if member.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, target.open("wb") as out:
        shutil.copyfileobj(source, out)


def _cleanup_dir(path: Path) -> None:
    """Move generated build directories into an archive instead of deleting them."""
    if not path.exists():
        return
    archive = Path(r"C:\Ycitus\build\Obsyc\stage-archive")
    archive.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(archive / (path.name + "-" + uuid.uuid4().hex[:6])))


def build_output(path: Path, *, clean: bool = False) -> Path:
    path = path.resolve()
    # Generated files must stay separate from the installed runtime and source.
    if not any(
        path.is_relative_to((ROOT / area).resolve()) and path != (ROOT / area).resolve()
        for area in (".build", "artifacts")
    ):
        raise ValueError("Output must be a subdirectory of .build/ or artifacts/")
    if path.exists() and any(path.iterdir()):
        if clean:
            _cleanup_dir(path)
        else:
            raise ValueError(f"Output is not empty; choose a new output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _is_native_library(path: Path) -> bool:
    name = path.name
    return name.endswith(".dll") or name.endswith(".so") or ".so." in name


def write_cooking_names(output: Path) -> None:
    """Ship only cooking names from the client handbook, without bundling the whole client."""
    data = ROOT / "resource/data"
    recipes = read_json(data / "cuisine_recipes.json")
    names = {recipe["name"] for recipe in recipes}
    names.update(slot["label"] for recipe in recipes for slot in recipe["ingredients"])
    names.update(item["name"] for item in read_json(data / "material_prices.json")["items"] if item.get("cookingTags"))
    packs = {}
    for language, source in read_json(data / "cooking_overlay.json")["handbooks"].items():
        labels = read_json(ROOT / "client/src/data/handbook" / f"{source}.json")["names"]
        packs[language] = {name: labels[name] for name in sorted(names) if name in labels}
    (output / "resource/data/cooking_names.json").write_text(json.dumps(packs, ensure_ascii=False), encoding="utf-8")


def copy_runtime_assets(output: Path) -> None:
    for directory in RUNTIME_DIRS:
        shutil.copytree(ROOT / directory, output / directory, ignore=runtime_ignored)
    write_cooking_names(output)
    shutil.copy2(ROOT / "interface.json", output / "interface.json")
    if (ROOT / "licenses").is_dir():
        shutil.copytree(ROOT / "licenses", output / "licenses", dirs_exist_ok=True)
    shutil.copytree(ROOT / "docs", output / "docs", ignore=runtime_ignored, dirs_exist_ok=True)
    for name in ("README.md", "README.en.md", "CHANGELOG.md",
                 "THIRD_PARTY_NOTICES.md", "LICENSE", "LICENSE.md"):
        if (ROOT / name).is_file():
            (output / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, output / name)


def install_locked_wheels(site_packages: Path, python_version: str, platform_tag: str) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("uv is required to install locked Python wheels; install uv from https://docs.astral.sh/uv/")
    site_packages.mkdir(parents=True, exist_ok=True)
    py_major_minor = ".".join(python_version.split(".")[:2])
    with tempfile.TemporaryDirectory(prefix="obsyc-uv-export-") as temp:
        exported = Path(temp) / "requirements.lock"
        subprocess.run(
            [
                uv, "export", "--quiet", "--frozen", "--no-default-groups",
                "--no-emit-project", "--no-annotate",
                "--output-file", str(exported),
            ],
            cwd=ROOT, check=True,
        )
        subprocess.run(
            [
                uv, "pip", "install",
                "--target", str(site_packages),
                "--python-version", py_major_minor,
                "--python-platform", platform_tag,
                "--no-deps",
                "--only-binary", ":all:",
                "--require-hashes",
                "--no-compile",
                "-r", str(exported),
            ],
            cwd=ROOT, check=True,
        )
    subprocess.run(
        [
            uv, "pip", "install",
            "--target", str(site_packages),
            "--python-version", py_major_minor,
            "--python-platform", platform_tag,
            "--no-deps",
            "--no-compile",
            str(ROOT),
        ],
        cwd=ROOT, check=True,
    )
    # Console entry points (e.g. f2py.exe) and uv's target lock file are not needed in the runtime.
    shutil.rmtree(site_packages / "bin", ignore_errors=True)
    (site_packages / ".lock").unlink(missing_ok=True)


def stage_obsycfw_from_wheels(site_packages: Path, output: Path, obsycfw_ver: str) -> None:
    """Copy locally rebuilt ObsycFramework native libs and ObsycAgentBinary into output/obsycfw/."""
    native_bin = Path(os.environ.get("OBSYC_FRAMEWORK_BIN", r"C:\Ycitus\build\Obsyc\ObsycFramework\install\bin"))
    if not native_bin.is_dir():
        raise FileNotFoundError(f"Expected rebuilt ObsycFramework libraries in: {native_bin}")
    obsycfw_dir = output / "obsycfw"
    if obsycfw_dir.exists():
        _cleanup_dir(obsycfw_dir)
    obsycfw_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(native_bin.iterdir()):
        if path.is_file() and _is_native_library(path):
            shutil.copy2(path, obsycfw_dir / path.name)

    agent_binary = site_packages / "ObsycAgentBinary"
    if agent_binary.is_dir():
        shutil.copytree(agent_binary, obsycfw_dir / "ObsycAgentBinary")

    license_src = ROOT / "licenses" / "ObsycFramework-LGPL-3.0.md"
    if not license_src.is_file():
        raise FileNotFoundError(f"ObsycFramework LGPL license not found: {license_src}")
    dest = output / "licenses" / "ObsycFramework-LGPL-3.0.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(license_src, dest)

    # This inventory is read only after a client-side library load failure.
    # Keeping it beside the native libraries also lets incremental updates replace it.
    framework_files = {
        path.name: {"size": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(obsycfw_dir.iterdir())
        if path.is_file() and not path.is_symlink() and _is_native_library(path)
    }
    if not framework_files:
        raise ValueError(f"No ObsycFramework native libraries found in {obsycfw_dir}")
    (obsycfw_dir / "integrity.json").write_text(json.dumps({
        "schema_version": 1, "obsycfw_version": obsycfw_ver, "files": framework_files,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(output: Path, *, verify: bool = True, clean: bool = False) -> Path:
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("This runtime targets Windows x64 only")
    if verify:
        verify_source()
    output = build_output(output, clean=clean)
    lock = read_json(ROOT / "build/runtime.lock.json")
    py_ver = pinned_python_version()
    obsycfw_ver = locked_obsycfw_version()
    py_tag = "".join(py_ver.split(".")[:2])
    python_archive = {
        "name": f"python-{py_ver}-embed-amd64.zip",
        "url": f"https://www.python.org/ftp/python/{py_ver}/python-{py_ver}-embed-amd64.zip",
        "sha256": lock["python_embed_sha256"],
    }
    with zipfile.ZipFile(download(python_archive)) as archive:
        for member in archive.infolist():
            extract_member(archive, member, output / "python", member.filename)
    (output / f"python/python{py_tag}._pth").write_text(
        f"python{py_tag}.zip\n.\nLib/site-packages\nimport site\n", encoding="utf-8")
    site_packages = output / "python/Lib/site-packages"
    install_locked_wheels(site_packages, py_ver, "x86_64-pc-windows-msvc")
    install_obsyc_binding_pack(site_packages)
    stage_obsycfw_from_wheels(site_packages, output, obsycfw_ver)
    copy_runtime_assets(output)
    shutil.copy2(ROOT / "build/runtime.lock.json", output / "runtime-manifest.json")
    verify_runtime(output)
    print(f"Runtime prepared: {output}", flush=True)
    return output


def verify_runtime(output: Path):
    output = output.resolve()
    # Importing main registers actions/recognitions; it does not start the socket server or control the game.
    check = """
import pathlib
import cv2, numpy
from obsyc.resource import Resource
from obsyc.tasker import Tasker
root = pathlib.Path.cwd()
Tasker.set_log_dir(str(root / 'debug'))
resource = Resource()
resource.use_cpu()
job = resource.post_bundle(root / 'resource').wait()
assert job.succeeded and resource.loaded, 'ObsycFramework resource loading failed'
print('Runtime verified: native imports, OCR and pipeline resource loading.')
"""
    env = os.environ.copy()
    env["OBSYCFW_BINARY_PATH"] = str(output / "obsycfw")
    env["PYTHONUTF8"] = "1"
    checks = [check,
              "import obsyc.agent.main, obsyc.mcp; "
              "print('Agent imports and action/recognition registrations verified.')"]
    # Resource/client and agent/server bindings require separate native library contexts.
    for code in checks:
        result = subprocess.run([str(output / "python/python.exe"), "-B", "-c", code],
                                cwd=output, env=env, timeout=180)
        if result.returncode:
            raise RuntimeError(f"Runtime verification failed with exit code {result.returncode}; see output above")
    # Agent startup runs without OBSYCFW_BINARY_PATH; importing obsyc.agent must
    # resolve <root>/obsycfw from the installed package path on its own.
    startup_env = os.environ.copy()
    startup_env.pop("OBSYCFW_BINARY_PATH", None)
    startup_env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [str(output / "python/python.exe"), "-B", "-c", "import obsyc.agent.main"],
        cwd=output / "python", env=startup_env, timeout=180,
    )
    if result.returncode:
        raise RuntimeError("Agent startup verification failed without OBSYCFW_BINARY_PATH")


def write_zip(path: Path, files, base: Path):
    base = base.resolve()
    temporary = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, strict_timestamps=False) as archive:
        for source in sorted(files):
            archive.write(source, source.resolve().relative_to(base).as_posix())
    temporary.replace(path)


def collect_dependency_licenses(output: Path):
    """Keep notices for installed JS packages and locally compiled registry crates."""
    output = output.resolve()
    index = []

    def collect(directory: Path, category: str, name: str, version: str, declared_license):
        notices = []
        for current, dirs, files in os.walk(directory):
            dirs[:] = [item for item in dirs if item not in {"node_modules", ".git", "target", "tests"}]
            for filename in files:
                upper = filename.upper()
                if not upper.startswith(("LICENSE", "LICENCE", "NOTICE", "COPYRIGHT", "COPYING")):
                    continue
                source = Path(current) / filename
                relative = source.relative_to(directory)
                destination = output / "licenses/dependencies" / category / f"{name.replace('/', '__')}@{version}" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                notices.append(destination.relative_to(output).as_posix())
        index.append({"ecosystem": category, "package": name, "version": version,
                      "declared_license": declared_license, "notices": notices})

    modules = ROOT / "client/node_modules/.pnpm"
    if not modules.is_dir():
        raise FileNotFoundError("Install the locked frontend dependencies before packaging")
    for package_json in sorted(modules.glob("*/node_modules/*/package.json")) + sorted(modules.glob("*/node_modules/@*/*/package.json")):
        if package_json.is_symlink() or package_json.parent.is_symlink():
            continue
        info = read_json(package_json)
        collect(package_json.parent, "npm", info["name"], info["version"], info.get("license"))

    cargo_home = Path(os.environ.get("CARGO_HOME") or
                      (ROOT / ".build/cargo" if (ROOT / ".build/cargo").is_dir() else Path.home() / ".cargo"))
    registry_src = cargo_home / "registry/src"
    registry_cache = cargo_home / "registry/cache"
    if not registry_src.is_dir() and not registry_cache.is_dir():
        raise FileNotFoundError("The Cargo registry cache from the client build is required for license collection")

    def collect_from_crate_archive(crate_path: Path, name: str, version: str):
        prefix = f"{name}-{version}/"
        declared_license = None
        notices = []
        dest_root = (output / "licenses/dependencies/cargo" / f"{name.replace('/', '__')}@{version}").resolve()
        with tarfile.open(crate_path, "r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                if member.isfile() and member.name == f"{prefix}Cargo.toml":
                    extracted = archive.extractfile(member)
                    if extracted is not None:
                        metadata = tomllib.loads(extracted.read().decode("utf-8"))["package"]
                        declared_license = metadata.get("license")
                    break
            for member in members:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                relative_str = member.name[len(prefix):]
                rel_path = PurePosixPath(relative_str)
                if not rel_path.parts or rel_path.is_absolute() or ".." in rel_path.parts:
                    continue
                if any(part in {"node_modules", ".git", "target", "tests"} for part in rel_path.parts[:-1]):
                    continue
                if not rel_path.parts[-1].upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYRIGHT", "COPYING")):
                    continue
                destination = dest_root.joinpath(*rel_path.parts).resolve()
                if not destination.is_relative_to(dest_root):
                    raise ValueError(f"Unsafe crate archive path: {member.name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is not None:
                    with extracted, destination.open("wb") as out_stream:
                        shutil.copyfileobj(extracted, out_stream)
                    notices.append(destination.relative_to(output.resolve()).as_posix())
        index.append({"ecosystem": "cargo", "package": name, "version": version,
                      "declared_license": declared_license, "notices": notices})

    packages = tomllib.loads((ROOT / "client/src-tauri/Cargo.lock").read_text(encoding="utf-8"))["package"]
    cargo_collected = 0
    for dependency in packages:
        if not dependency.get("source", "").startswith("registry+"):
            continue
        directories = list(registry_src.glob(f"*/{dependency['name']}-{dependency['version']}")) if registry_src.is_dir() else []
        if directories:
            directory = directories[0]
            metadata = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))["package"]
            collect(directory, "cargo", dependency["name"], dependency["version"], metadata.get("license"))
            cargo_collected += 1
            continue
        crates = list(registry_cache.glob(f"*/{dependency['name']}-{dependency['version']}.crate")) if registry_cache.is_dir() else []
        if crates:
            collect_from_crate_archive(crates[0], dependency["name"], dependency["version"])
            cargo_collected += 1
            continue
        # Dependencies for other target platforms were not downloaded or compiled locally.
    if cargo_collected == 0:
        raise FileNotFoundError("No compiled Cargo crate sources or .crate archives found for license collection")
    path = output / "licenses/dependencies/index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Preserved license files for {len(index)} installed JS/Rust dependencies.", flush=True)


# Repo files outside client/ embedded into obsyc.exe at build time, by Rust's include_str!() or with its pages.
CLIENT_EMBEDDED_INPUTS = (
    "build/resource-packs/living-icons.json",
    "build/update-mirrors.json",
    "resource/data/bag_items.json",
    "resource/data/cuisine_proficiency.json",
    "resource/data/cuisine_recipes.json",
    "resource/data/cuisine_renamed.json",
    "resource/data/diagnostic_images.json",
    "resource/data/ingredient_kinds.json",
    "resource/data/item_places.json",
    "resource/data/living_items.json",
    "resource/data/material_prices.json",
    "src/obsyc/agent/no_catch_minutes.json",
)


def expected_client_version(root: Path | None = None) -> str:
    pkg = read_json((root or ROOT) / "client/package.json")
    version = pkg.get("version") if isinstance(pkg, dict) else None
    if not isinstance(version, str) or not re_version(version):
        raise ValueError(f"Invalid client/package.json version: {version!r}")
    return version


def verify_client_versions(root: Path) -> None:
    expected = expected_client_version(root)
    cargo = root / "client/src-tauri"
    if read_json(cargo / "tauri.conf.json").get("version") != "../package.json":
        raise ValueError("tauri.conf.json version must reference ../package.json")

    manifest = tomllib.loads((cargo / "Cargo.toml").read_text(encoding="utf-8-sig"))
    workspace = manifest["workspace"]
    if workspace["package"]["version"] != expected:
        raise ValueError(f"Cargo.toml [workspace.package].version must match client/package.json ({expected})")

    lock = tomllib.loads((cargo / "Cargo.lock").read_text(encoding="utf-8-sig"))
    local = {pkg["name"]: pkg["version"] for pkg in lock["package"] if "source" not in pkg}
    for member in workspace["members"]:
        path = cargo / member / "Cargo.toml"
        member_manifest = manifest if member == "." else tomllib.loads(path.read_text(encoding="utf-8-sig"))
        package = member_manifest["package"]
        if package.get("version") != {"workspace": True}:
            raise ValueError(f"{path.relative_to(root)} must use version.workspace = true")
        name = package["name"]
        if local.get(name) != expected:
            raise ValueError(f"Cargo.lock must contain local package {name} at version {expected}")


def client_embedded_input_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in CLIENT_EMBEDDED_INPUTS:
        path = ROOT / rel
        if not path.is_file():
            raise ValueError(f"Missing compile-time embedded client input: {rel}")
        hashes[rel] = sha256(path)
    return hashes


def validate_client_cache(cache_dir: Path) -> tuple[Path, Path]:
    cache_dir = cache_dir.resolve()
    exe_path = cache_dir / "obsyc.exe"
    licenses_dir = cache_dir / "licenses/dependencies"
    meta_path = cache_dir / "meta.json"
    for required in (exe_path, cache_dir / "obsycd.exe", licenses_dir / "index.json", meta_path):
        if not required.is_file():
            raise ValueError(f"Client cache missing {required.name}: {required}")
    meta = read_json(meta_path)
    expected_version = expected_client_version()
    if meta.get("client_version") != expected_version:
        raise ValueError(f"Client cache version mismatch: cached {meta.get('client_version')} != {expected_version}")
    if meta.get("embedded_inputs") != client_embedded_input_hashes():
        raise ValueError("Client cache embedded input SHA-256 mismatch")
    return exe_path, licenses_dir


def save_client_cache(cache_dir: Path, executable: Path, licenses_dir: Path) -> None:
    cache_dir = cache_dir.resolve()
    if cache_dir.exists():
        _cleanup_dir(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(executable, cache_dir / "obsyc.exe")
    shutil.copy2(executable.with_name("obsycd.exe"), cache_dir / "obsycd.exe")
    shutil.copytree(licenses_dir, cache_dir / "licenses/dependencies")
    meta = {
        "client_version": expected_client_version(),
        "embedded_inputs": client_embedded_input_hashes(),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def find_makensis() -> Path | None:
    candidates = [os.environ.get("OBSYC_MAKENSIS"), shutil.which("makensis.exe"), shutil.which("makensis")]
    if nsisdir := os.environ.get("NSISDIR"):
        candidates.append(str(Path(nsisdir) / "makensis.exe"))
    candidates.extend([r"C:\Program Files (x86)\NSIS\makensis.exe", r"C:\Program Files\NSIS\makensis.exe"])
    candidates.extend(str(p) for p in sorted((ROOT / ".build/nsis").glob("*/makensis.exe")))
    return next((Path(p).resolve() for p in candidates if p and Path(p).is_file()), None)


def staged_release_files(stage_dir: Path) -> list[Path]:
    stage_root = stage_dir.resolve()
    files: list[Path] = []
    for p in stage_root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(stage_root)
        top_lower = rel.parts[0].lower()
        if (
            top_lower in USER_DATA_DIRS
            or top_lower.startswith(UPGRADE_STASH_PREFIX)
            or "__pycache__" in rel.parts
            or not p.resolve().is_relative_to(stage_root)
            or p.suffix.lower() == ".pdb"
            or is_local_helper(p, root=stage_root)
        ):
            continue
        files.append(p)
    return sorted(files)


def nsis_string(value: str) -> str:
    if any(ord(c) < 32 for c in value):
        raise ValueError("Control character in installer path")
    return value.replace("$", "$$").replace('"', '$\\"')


def resolve_installer_project(stage_dir: Path, project: str | None = None) -> str:
    candidate: str | None = project
    if candidate is None:
        interface_path = stage_dir / "interface.json"
        if interface_path.is_file():
            raw_name = read_json(interface_path).get("name")
            if isinstance(raw_name, str) and raw_name != "":
                candidate = raw_name
    if isinstance(candidate, str) and any(
        ord(c) < 32 or ord(c) == 127 or c in {'"', "'", "`", "\\"} for c in candidate
    ):
        raise ValueError(f"Invalid installer project name: {candidate!r}")
    return candidate.strip() if isinstance(candidate, str) and candidate.strip() else "Obsyc"


class InstallerIncludes(NamedTuple):
    install: Path
    uninstall: Path
    stash: Path
    restore: Path
    size_kib: int


def write_installer_includes(stage_dir: Path, include_dir: Path) -> InstallerIncludes:
    stage_dir = stage_dir.resolve()
    include_dir = include_dir.resolve()
    include_dir.mkdir(parents=True, exist_ok=True)
    files = staged_release_files(stage_dir)
    ordered = sorted(
        ((source, source.relative_to(stage_dir)) for source in files),
        key=lambda item: (
            len(item[1].parts) > 1,
            item[1].parent.as_posix().lower(),
            item[1].parent.as_posix(),
            item[1].name.lower(),
            item[1].as_posix(),
        ),
    )
    install_lines, uninstall_lines, directories = [], [], set()
    seen_top_by_lower: dict[str, tuple[str, bool]] = {}
    managed_dirs, managed_files = set(), set()
    previous_parent = None
    for source, rel in ordered:
        top = rel.parts[0]
        top_lower = top.lower()
        is_dir = len(rel.parts) > 1
        if top_lower in FORBIDDEN_MANAGED_DIRS or top_lower.startswith(UPGRADE_STASH_PREFIX):
            raise ValueError(f"Refusing to manage protected entry in installer: {top}")
        prior = seen_top_by_lower.setdefault(top_lower, (top, is_dir))
        if prior != (top, is_dir):
            raise ValueError(f"Case-insensitive collision in installer top-level entry: {top}")
        (managed_dirs if is_dir else managed_files).add(top)
        parent = "" if rel.parent == Path(".") else str(rel.parent).replace("/", "\\")
        if parent != previous_parent:
            output_path = "$INSTDIR" + ("\\" + nsis_string(parent) if parent else "")
            install_lines.append(f'SetOutPath "{output_path}"')
            install_lines.append("IfErrors upgrade_rollback_abort")
            previous_parent = parent
        install_lines.append(f'File "/oname={nsis_string(rel.name)}" "{nsis_string(str(source))}"')
        uninstall_lines.append(f'Delete "$INSTDIR\\{nsis_string(str(rel).replace(chr(47), chr(92)))}"')
        directories.update(p for p in rel.parents if p != Path("."))
    uninstall_lines.extend(f'RMDir "$INSTDIR\\{nsis_string(str(p).replace(chr(47), chr(92)))}"'
                           for p in sorted(directories, key=lambda p: (-len(p.parts), str(p))))
    # Stash only entries managed by the new release; unrecognized entries in $INSTDIR may belong to the user.
    managed_entries = sorted(managed_dirs) + sorted(managed_files)
    stash_lines = [f'Push "{nsis_string(name)}"\nCall StashManagedEntry' for name in managed_entries]
    restore_lines = [f'Push "{nsis_string(name)}"\nCall RestoreManagedEntry' for name in managed_entries]
    install_include = include_dir / "install-files.nsh"
    uninstall_include = include_dir / "uninstall-files.nsh"
    stash_include = include_dir / "stash-managed-entries.nsh"
    restore_include = include_dir / "restore-managed-entries.nsh"
    install_include.write_text("\n".join(install_lines) + "\n", encoding="utf-8-sig")
    uninstall_include.write_text("\n".join(uninstall_lines) + "\n", encoding="utf-8-sig")
    stash_include.write_text("\n".join(stash_lines) + ("\n" if stash_lines else ""), encoding="utf-8-sig")
    restore_include.write_text("\n".join(restore_lines) + ("\n" if restore_lines else ""), encoding="utf-8-sig")
    size_kib = (sum(p.stat().st_size for p in files) + 1023) // 1024
    return InstallerIncludes(install_include, uninstall_include, stash_include, restore_include, size_kib)


def build_installer(stage_dir: Path, version: str, output_exe: Path, *,
                    makensis_path: Path | None = None, project: str | None = None) -> Path:
    compiler = makensis_path or find_makensis()
    if compiler is None:
        raise FileNotFoundError("NSIS 3 makensis.exe not found; set OBSYC_MAKENSIS or use --installer skip")
    if not re_version(version):
        raise ValueError("Invalid installer version")
    stage_dir = stage_dir.resolve()
    if not (stage_dir / "Obsyc.exe").is_file():
        raise ValueError("Installer input must contain Obsyc.exe at its root")
    app_project = resolve_installer_project(stage_dir, project)
    output_exe = output_exe.resolve()
    output_exe.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="obsyc-installer-") as temp:
        includes = write_installer_includes(stage_dir, Path(temp))
        command = [str(compiler), "/INPUTCHARSET", "UTF8", f"/DAPP_VERSION={version}",
                   f"/DAPP_PROJECT={nsis_string(app_project)}",
                   f"/DUPGRADE_STASH_PREFIX={UPGRADE_STASH_PREFIX}",
                   f"/DOUTPUT_FILE={output_exe}", f"/DINSTALL_FILES={includes.install}",
                   f"/DUNINSTALL_FILES={includes.uninstall}",
                   f"/DSTASH_MANAGED_ENTRIES={includes.stash}",
                   f"/DRESTORE_MANAGED_ENTRIES={includes.restore}",
                   f"/DAPP_ICON={ROOT / 'client/src-tauri/icons/icon.ico'}",
                   f"/DAPP_SIZE_KIB={includes.size_kib}",
                   str(ROOT / "build/installer/obsyc.nsi")]
        subprocess.run(command, cwd=ROOT, check=True)
    if not output_exe.is_file() or not output_exe.stat().st_size:
        raise ValueError("NSIS did not produce an installer")
    return output_exe


def re_version(version: str) -> bool:
    import re
    return re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?", version) is not None


def installer_from_input(input_path: Path, output: Path | None = None) -> Path:
    with tempfile.TemporaryDirectory(prefix="obsyc-installer-input-") as temp:
        if input_path.is_dir():
            stage = input_path.resolve()
        elif zipfile.is_zipfile(input_path):
            stage = Path(temp)
            with zipfile.ZipFile(input_path) as archive:
                for entry in archive.infolist():
                    relative = PurePosixPath(entry.filename.replace("\\", "/"))
                    if relative.is_absolute() or ".." in relative.parts or any(":" in p for p in relative.parts):
                        raise ValueError("Unsafe installer ZIP path")
                    archive.extract(entry, stage)
            if not (stage / "Obsyc.exe").is_file():
                roots = [p.parent for p in stage.glob("*/Obsyc.exe")]
                if len(roots) != 1:
                    raise ValueError("ZIP must contain one Obsyc runtime")
                stage = roots[0]
        else:
            raise ValueError("Installer --input must be a portable ZIP or runtime directory")
        version = read_json(stage / "interface.json")["version"]
        return build_installer(stage, version, output or ROOT / "artifacts" / f"Obsyc-v{version}-win-x86_64-setup.exe")


def package(executable: Path, *, client_cache: Path | None = None, save_cache: Path | None = None,
            installer_mode: Literal["auto", "required", "skip"] = "auto",
            signing_key_pem: str | None = None) -> None:
    signing_key = signing_key_pem if signing_key_pem is not None else os.environ.get("INTEGRITY_SIGNING_KEY", "")
    if installer_mode not in {"auto", "required", "skip"}:
        raise ValueError("Invalid installer mode")
    compiler = None if installer_mode == "skip" else find_makensis()
    if installer_mode == "required" and compiler is None:
        raise FileNotFoundError("NSIS 3 makensis.exe is required for this package build")
    cached_licenses: Path | None = None
    if client_cache is not None:
        executable, cached_licenses = validate_client_cache(client_cache)
    elif not executable.is_file():
        raise FileNotFoundError(f"Build the desktop client first: {executable}")
    files = verify_source()
    version = read_json(ROOT / "interface.json")["version"]
    stage = ROOT / ".build/staging" / uuid.uuid4().hex
    try:
        stage = prepare(stage, verify=False)
        shutil.copy2(executable, stage / "Obsyc.exe")
        shutil.copy2(executable.with_name("obsycd.exe"), stage / "obsycd.exe")
        if cached_licenses is not None:
            shutil.copytree(cached_licenses, stage / "licenses/dependencies", dirs_exist_ok=True)
            print(f"Reused verified prebuilt desktop client cache: {client_cache}", flush=True)
        else:
            collect_dependency_licenses(stage)
            if save_cache is not None:
                save_client_cache(save_cache, executable, stage / "licenses/dependencies")
                print(f"Saved prebuilt desktop client cache: {save_cache}", flush=True)
        manifest_path, _ = gim.generate_and_sign(
            stage,
            platform="windows-x86_64",
            version=version,
            client_version=expected_client_version(ROOT),
            signing_key_pem=signing_key,
        )
        # Runtime checks produce logs; only selected release files enter the archive.
        release_files = staged_release_files(stage)
        stage_resolved = stage.resolve()
        gim.assert_archive_covers_manifest(
            manifest_path,
            (p.relative_to(stage_resolved).as_posix() for p in release_files),
        )
        out = ROOT / "artifacts"
        binary_zip = out / f"Obsyc-v{version}-win-x86_64.zip"
        source_zip = out / f"Obsyc-v{version}-source.zip"
        write_zip(binary_zip, release_files, stage)
        write_zip(source_zip, files, ROOT)
        packages = [binary_zip, source_zip]
        installer_exe = out / f"Obsyc-v{version}-win-x86_64-setup.exe"
        if compiler is not None:
            packages.append(build_installer(stage, version, installer_exe, makensis_path=compiler))
        else:
            print("Installer skipped (--installer skip or NSIS unavailable); portable and source archives are unchanged.", flush=True)
            # Do not accidentally upload a stale installer from a prior package run.
            installer_exe.unlink(missing_ok=True)
        checksum_path = out / f"Obsyc-v{version}-SHA256SUMS.txt"
        checksum_path.write_text("".join(f"{sha256(path)}  {path.name}\n" for path in packages), encoding="utf-8")
        print(f"Release package: {binary_zip}\nCorresponding source: {source_zip}\nChecksums: {checksum_path}", flush=True)
    finally:
        if stage.exists():
            _cleanup_dir(stage)


DEFAULT_SIGNING_KEY_REL = Path(".obsyc") / "obsyc-signing-key.pem"


def resolve_integrity_signing_key() -> str:
    """Resolve the Obsyc Ed25519 signing key for CLI package builds."""
    inline = os.environ.get("INTEGRITY_SIGNING_KEY", "").strip()
    if inline:
        return inline
    candidates: list[Path] = []
    custom = os.environ.get("OBSYC_SIGNING_KEY_FILE", "").strip()
    if custom:
        candidates.append(Path(custom).expanduser())
    candidates.append(Path.home() / DEFAULT_SIGNING_KEY_REL)
    for candidate in candidates:
        try:
            if candidate.is_file():
                key = candidate.read_text(encoding="utf-8").strip()
                if key:
                    print(f"Using integrity signing key: {candidate}", flush=True)
                    return key
        except OSError:
            continue
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Verify source manifests and list the public source scope")
    runtime = sub.add_parser("prepare", help="Download, assemble and verify a clean runtime")
    runtime.add_argument("--output", type=Path, required=True)
    runtime.add_argument("--clean", action="store_true", help="Replace an existing directory under .build/ or artifacts/")
    verify = sub.add_parser("verify-runtime", help="Verify an already prepared runtime")
    verify.add_argument("--output", type=Path, required=True)
    release = sub.add_parser("package", help="Package a newly built executable with a clean runtime")
    release.add_argument("--executable", type=Path, default=ROOT / "client/src-tauri/target/release/obsyc.exe")
    release.add_argument("--installer", choices=("auto", "required", "skip"), default="auto")
    installer = sub.add_parser("installer", help="Build an NSIS installer from a portable ZIP or clean staged runtime")
    installer.add_argument("--input", type=Path, required=True)
    installer.add_argument("--output", type=Path)
    release.add_argument("--client-cache", type=Path, default=None,
                         help="Reuse a verified prebuilt client cache directory (obsyc.exe + dependency licenses)")
    release.add_argument("--save-client-cache", type=Path, default=None,
                         help="Save freshly built obsyc.exe and dependency licenses to a cache directory")
    args = parser.parse_args()
    if args.command == "check":
        files = verify_source()
        manifest = ROOT / ".build/source-files.txt"
        manifest.parent.mkdir(exist_ok=True)
        manifest.write_text("\n".join(sorted(path.relative_to(ROOT).as_posix() for path in files)) + "\n", encoding="utf-8")
        print(f"Public source inventory: {manifest}")
    elif args.command == "prepare":
        prepare(args.output, clean=args.clean)
    elif args.command == "verify-runtime":
        verify_runtime(args.output)
    elif args.command == "installer":
        print(f"Installer: {installer_from_input(args.input, args.output)}", flush=True)
    else:
        signing_key = os.environ.pop("INTEGRITY_SIGNING_KEY", "").strip() or resolve_integrity_signing_key()
        require_sign = os.environ.get("OBSYC_REQUIRE_INTEGRITY_SIGNATURE", "1").strip().lower() not in ("0", "false", "no")
        if require_sign and not signing_key:
            raise RuntimeError(
                "未找到完整性签名私钥。请设置 INTEGRITY_SIGNING_KEY 或 OBSYC_SIGNING_KEY_FILE，"
                "或将私钥放到 ~/.obsyc/obsyc-signing-key.pem；"
                "如确实要生成未签名包，请设 OBSYC_REQUIRE_INTEGRITY_SIGNATURE=0。"
            )
        package(
            args.executable.resolve(),
            client_cache=args.client_cache.resolve() if args.client_cache else None,
            save_cache=args.save_client_cache.resolve() if args.save_client_cache else None,
            installer_mode=args.installer,
            signing_key_pem=signing_key,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Build preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
