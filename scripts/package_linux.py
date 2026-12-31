"""Prepare, verify, and package a portable Linux x86_64 tar.gz build.

Requires Python 3.11+ on the build host. Uses only the standard library and
reuses source/license verification helpers from scripts/release.py.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import release  # noqa: E402

ROOT = release.ROOT

LAUNCHER_SCRIPT = """#!/usr/bin/env sh
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OBSYCFW_BINARY_PATH="$DIR/obsycfw"
export LD_LIBRARY_PATH="$DIR/obsycfw${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$DIR"
exec "$DIR/Obsyc" "$@"
"""

PYTHON_STDLIB_EXCLUDES = {
    "ensurepip",
    "idlelib",
    "pydoc_data",
    "test",
    "tests",
    "tkinter",
    "turtledemo",
}

ARCHIVE_SKIP_TOP_DIRS = {"debug", "debug_exports", "cache", "config", "logs", "screenshots"}


def validate_internal_symlinks(root: Path) -> None:
    """Ensure every symlink under root is relative, stays inside root, and resolves."""
    root_resolved = root.resolve()
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in [*dirs, *files]:
            entry = current_path / name
            if not entry.is_symlink():
                continue
            link_target = os.readlink(entry)
            if os.path.isabs(link_target):
                raise ValueError(f"Absolute symlink is not portable: {entry} -> {link_target}")
            resolved = (entry.parent / link_target).resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ValueError(f"Symlink escapes runtime root: {entry} -> {link_target}")
            if not resolved.exists():
                raise ValueError(f"Broken symlink in runtime: {entry} -> {link_target}")


def find_managed_python_home(python_version: str) -> Path:
    """Locate uv's managed standalone relocatable CPython home directory."""
    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("uv is required to locate standalone Python")
    result = subprocess.run(
        [uv, "python", "find", "--managed-python", python_version],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    py_exec = Path(result.stdout.strip())
    if not py_exec.exists():
        raise FileNotFoundError(f"Managed Python executable not found: {py_exec}")
    if py_exec.parent.name != "bin":
        raise ValueError(f"Unexpected standalone Python layout: {py_exec}")
    return py_exec.parent.parent.resolve()


def stage_standalone_python(python_home: Path, output: Path, python_version: str) -> Path:
    """Copy a relocatable standalone CPython tree into output/python."""
    py_major_minor = ".".join(python_version.split(".")[:2])
    dest = output / "python"
    stdlib_rel = Path("lib") / f"python{py_major_minor}"

    def ignore_python_entries(directory: str, names: list[str]) -> list[str]:
        current = Path(directory)
        rel = current.relative_to(python_home)
        ignored: list[str] = []
        for name in names:
            if name == "__pycache__" or name.endswith((".pyc", ".pyo", ".a")):
                ignored.append(name)
                continue
            if rel == Path(".") and name in {"include", "share"}:
                ignored.append(name)
                continue
            if rel == Path("lib") and name == "pkgconfig":
                ignored.append(name)
                continue
            if rel == stdlib_rel and (name in PYTHON_STDLIB_EXCLUDES or name.startswith("config-")):
                ignored.append(name)
                continue
        return ignored

    shutil.copytree(python_home, dest, symlinks=True, ignore=ignore_python_entries)

    # Remove unneeded developer/GUI wrapper scripts or broken symlinks in bin/.
    bin_dir = dest / "bin"
    keep_bin = {f"python{py_major_minor}", "python3", "python"}
    if bin_dir.is_dir():
        for entry in list(bin_dir.iterdir()):
            if entry.name not in keep_bin:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()

    if not (bin_dir / "python3").exists():
        if (bin_dir / f"python{py_major_minor}").exists():
            os.symlink(f"python{py_major_minor}", bin_dir / "python3")
        else:
            raise FileNotFoundError(f"Standalone Python missing bin/python3: {dest}")

    # Prune any broken symlinks left over after dropping excluded dev trees (e.g. tcl/tk).
    for current, dirs, files in os.walk(dest, followlinks=False):
        current_path = Path(current)
        for name in [*dirs, *files]:
            entry = current_path / name
            if entry.is_symlink() and not (entry.parent / os.readlink(entry)).exists():
                entry.unlink()

    validate_internal_symlinks(dest)
    return dest


def verify_linux_runtime(runtime_dir: Path, *, check_agent: bool = True) -> None:
    """Verify bundled Python, native dependencies, ObsycFramework resources, and agent imports."""
    runtime_dir = runtime_dir.resolve()
    python_exec = runtime_dir / "python/bin/python3"
    if not python_exec.exists():
        raise FileNotFoundError(f"Bundled Python not found: {python_exec}")

    check_core = """
import pathlib
import cv2, numpy
from obsyc.resource import Resource
from obsyc.tasker import Tasker
from obsyc.agent.ort_ctypes import find_onnxruntime_dll
root = pathlib.Path.cwd()
ort = find_onnxruntime_dll()
assert ort is not None and ort.exists(), f'ONNX Runtime shared library not found in {root / "obsycfw"}'
Tasker.set_log_dir(str(root / 'debug'))
resource = Resource()
resource.use_cpu()
job = resource.post_bundle(root / 'resource').wait()
assert job.succeeded and resource.loaded, 'ObsycFramework resource loading failed'
print(f'Linux runtime verified: native imports, ORT ({ort.name}), OCR and pipeline resources.')
"""
    env = os.environ.copy()
    obsycfw_dir = str(runtime_dir / "obsycfw")
    env["OBSYCFW_BINARY_PATH"] = obsycfw_dir
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{obsycfw_dir}:{existing_ld}" if existing_ld else obsycfw_dir
    env["PYTHONUTF8"] = "1"

    checks = [check_core]
    if check_agent:
        checks.append(
            "import obsyc.agent.main, obsyc.mcp; "
            "print('Linux agent imports and action/recognition registrations verified.')"
        )
    for code in checks:
        result = subprocess.run(
            [str(python_exec), "-B", "-c", code],
            cwd=runtime_dir,
            env=env,
            timeout=180,
        )
        if result.returncode:
            raise RuntimeError(f"Linux runtime verification failed (exit {result.returncode})")


def collect_tar_entries(stage: Path) -> list[Path]:
    """Collect sorted release entries (regular files and symlinks) from a staged directory."""
    entries: list[Path] = []
    stage_resolved = stage.resolve()
    for current, dirs, files in os.walk(stage_resolved, followlinks=False):
        current_path = Path(current)
        rel_dir = current_path.relative_to(stage_resolved)
        pruned_dirs: list[str] = []
        for dirname in sorted(dirs):
            full_dir = current_path / dirname
            rel_parts = (rel_dir / dirname).parts if rel_dir != Path(".") else (dirname,)
            if rel_parts[0] in ARCHIVE_SKIP_TOP_DIRS or dirname == "__pycache__":
                continue
            if release.is_local_helper(full_dir, root=stage_resolved):
                continue
            if full_dir.is_symlink():
                entries.append(full_dir)
            else:
                pruned_dirs.append(dirname)
        dirs[:] = pruned_dirs

        for filename in sorted(files):
            full_file = current_path / filename
            rel_parts = (rel_dir / filename).parts if rel_dir != Path(".") else (filename,)
            if rel_parts[0] in ARCHIVE_SKIP_TOP_DIRS:
                continue
            if full_file.suffix.lower() == ".pdb":
                continue
            if release.is_local_helper(full_file, root=stage_resolved):
                continue
            entries.append(full_file)
    return sorted(entries, key=lambda p: p.relative_to(stage_resolved).as_posix())


def write_tar_gz(archive_path: Path, entries: list[Path], base: Path) -> Path:
    """Write a reproducible gzip-compressed tar archive preserving symlinks and modes."""
    archive_path = archive_path.resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name + ".partial")
    base_resolved = base.resolve()

    def normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = 0
        info.gid = 0
        info.uname = "root"
        info.gname = "root"
        return info

    try:
        with tarfile.open(temporary, "w:gz", compresslevel=6) as tar:
            for source in entries:
                arcname = source.relative_to(base_resolved).as_posix()
                tar.add(source, arcname=arcname, recursive=False, filter=normalize)
        temporary.replace(archive_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return archive_path


def verify_tarball_relocatable(archive_path: Path) -> None:
    """Extract the generated tarball into a fresh directory and verify binary + Python runtime."""
    with tempfile.TemporaryDirectory(prefix="obsyc-linux-smoke-") as temp:
        dest = Path(temp) / "extracted"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(dest, filter="tar")
        exe = dest / "Obsyc"
        launcher = dest / "Obsyc.sh"
        for required in (exe, launcher, dest / "interface.json", dest / "obsycfw/libObsycFramework.so"):
            if not required.exists():
                raise RuntimeError(f"Tarball missing required entry: {required.name}")
        if not all(os.access(dest / name, os.X_OK) for name in ("obsycd", "obsycd.sh")):
            raise RuntimeError("Tarball obsycd missing or not executable")
        if not os.access(exe, os.X_OK):
            raise RuntimeError("Tarball Obsyc binary is not executable")
        if not os.access(launcher, os.X_OK):
            raise RuntimeError("Tarball Obsyc.sh launcher is not executable")
        validate_internal_symlinks(dest / "obsycfw")
        validate_internal_symlinks(dest / "python")
        verify_linux_runtime(dest, check_agent=False)
        ldd = shutil.which("ldd")
        if ldd:
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = str(dest / "obsycfw")
            res = subprocess.run([ldd, str(exe)], capture_output=True, text=True, env=env)
            missing = [line.strip() for line in res.stdout.splitlines() if "not found" in line]
            if missing:
                raise RuntimeError(f"Obsyc binary has unresolved shared libraries: {missing}")
    print(f"Relocatable tarball smoke test passed: {archive_path.name}", flush=True)


def prepare_linux_runtime(
    output: Path,
    *,
    python_home: Path | None = None,
    verify: bool = True,
    clean: bool = False,
) -> Path:
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("This packager targets Linux x86_64 only")
    if verify:
        release.verify_source()
    output = release.build_output(output, clean=clean)
    py_ver = release.pinned_python_version()
    obsycfw_ver = release.locked_obsycfw_version()

    resolved_python_home = python_home.resolve() if python_home else find_managed_python_home(py_ver)
    stage_standalone_python(resolved_python_home, output, py_ver)

    py_major_minor = ".".join(py_ver.split(".")[:2])
    site_packages = output / "python" / "lib" / f"python{py_major_minor}" / "site-packages"
    release.install_locked_wheels(site_packages, py_ver, "x86_64-unknown-linux-gnu")
    release.stage_obsycfw_from_wheels(site_packages, output, obsycfw_ver)
    validate_internal_symlinks(output / "obsycfw")
    release.copy_runtime_assets(output)

    verify_linux_runtime(output, check_agent=True)
    print(f"Linux runtime prepared: {output}", flush=True)
    return output


def package_linux(
    executable: Path,
    *,
    python_home: Path | None = None,
    output_dir: Path | None = None,
    signing_key_pem: str | None = None,
) -> tuple[Path, Path]:
    signing_key = signing_key_pem if signing_key_pem is not None else os.environ.get("INTEGRITY_SIGNING_KEY", "")
    if not executable.is_file():
        raise FileNotFoundError(f"Build the Linux desktop client first: {executable}")
    strip = shutil.which("strip")
    if strip is None:
        raise FileNotFoundError("Linux packaging requires strip from GNU binutils")
    release.verify_source()
    version = release.read_json(ROOT / "interface.json")["version"]
    stage = ROOT / ".build/staging" / f"linux-{uuid.uuid4().hex}"
    try:
        stage = prepare_linux_runtime(stage, python_home=python_home, verify=False)

        binary_dst = stage / "Obsyc"
        daemon_dst = stage / "obsycd"
        shutil.copy2(executable, binary_dst)
        os.chmod(binary_dst, 0o755)
        shutil.copy2(executable.with_name("obsycd"), daemon_dst)
        os.chmod(daemon_dst, 0o755)
        # Keep Cargo's debug info for diagnostics. Hash only the final packaged copies.
        subprocess.run([strip, "--strip-debug", binary_dst, daemon_dst], check=True)

        daemon_launcher = stage / "obsycd.sh"
        daemon_launcher.write_text(LAUNCHER_SCRIPT.replace('"$DIR/Obsyc"', '"$DIR/obsycd"'), encoding="utf-8", newline="\n")
        os.chmod(daemon_launcher, 0o755)

        launcher_dst = stage / "Obsyc.sh"
        launcher_dst.write_text(LAUNCHER_SCRIPT, encoding="utf-8", newline="\n")
        os.chmod(launcher_dst, 0o755)

        release.collect_dependency_licenses(stage)
        _build_dir = str(ROOT / "build")
        if _build_dir not in sys.path:
            sys.path.insert(0, _build_dir)
        import integrity_manifest as gim
        manifest_path, _ = gim.generate_and_sign(
            stage,
            platform="linux-x86_64",
            version=version,
            client_version=release.expected_client_version(ROOT),
            signing_key_pem=signing_key,
        )

        entries = collect_tar_entries(stage)
        stage_resolved = stage.resolve()
        gim.assert_archive_covers_manifest(
            manifest_path,
            (p.relative_to(stage_resolved).as_posix() for p in entries),
        )
        out = (output_dir or (ROOT / "artifacts")).resolve()
        archive_path = out / f"Obsyc-v{version}-linux-x86_64.tar.gz"
        write_tar_gz(archive_path, entries, stage)
        verify_tarball_relocatable(archive_path)

        checksum_path = out / f"{archive_path.name}.sha256"
        checksum_path.write_text(f"{release.sha256(archive_path)}  {archive_path.name}\n", encoding="utf-8")
        size_mib = archive_path.stat().st_size / (1024 * 1024)
        print(f"Linux release archive: {archive_path} ({size_mib:.1f} MiB)\nChecksum: {checksum_path}", flush=True)
        return archive_path, checksum_path
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Assemble and verify a clean Linux x86_64 runtime")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--python-home", type=Path, default=None)
    prep.add_argument("--clean", action="store_true", help="Replace an existing directory under .build/ or artifacts/")

    pkg = sub.add_parser("package", help="Package a built Linux binary into a portable tar.gz")
    pkg.add_argument("--executable", type=Path, default=ROOT / "client/src-tauri/target/release/mxu")
    pkg.add_argument("--python-home", type=Path, default=None)
    pkg.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")

    args = parser.parse_args()
    if args.command == "prepare":
        prepare_linux_runtime(args.output, python_home=args.python_home, clean=args.clean)
    else:
        signing_key = os.environ.pop("INTEGRITY_SIGNING_KEY", "")
        package_linux(
            args.executable.resolve(),
            python_home=args.python_home.resolve() if args.python_home else None,
            output_dir=args.output_dir,
            signing_key_pem=signing_key,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Linux packaging failed: {error}", file=sys.stderr)
        sys.exit(1)
