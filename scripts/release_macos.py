"""Prepare a pinned ARM64 runtime and package a signed macOS app/DMG.

Requires macOS 14+, Apple Silicon and Python 3.12+ on the build host.
Client tests are separate from runtime/build verification.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import release

ROOT = release.ROOT
LOCK = ROOT/"build/runtime.macos.lock.json"
ENTITLEMENTS = ROOT/"client/src-tauri/Entitlements.macos.plist"


def read_lock():
    lock = release.read_json(LOCK)
    if lock["platform"] != "macos-aarch64" or lock["schema_version"] != 1:
        raise ValueError("Unsupported macOS runtime lock")
    for artifact in (lock["python"], lock["obsycfw"], *lock["wheels"]):
        if len(artifact["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in artifact["sha256"]):
            raise ValueError(f"Invalid SHA-256: {artifact['name']}")
    expected = {f"{wheel['package']}=={wheel['version']}" for wheel in lock["wheels"]}
    requirements = {line for line in (ROOT/"requirements.macos.txt").read_text().splitlines()
                    if line and not line.startswith("#")}
    hashes = {f"{wheel['package']}=={wheel['version']} --hash=sha256:{wheel['sha256']}" for wheel in lock["wheels"]}
    locked = {line for line in (ROOT/"requirements.macos.lock").read_text().splitlines()
              if line and not line.startswith("#")}
    if requirements != expected or locked != hashes:
        raise ValueError("macOS requirements and runtime lock differ")
    return lock


def native_host():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("macOS runtime packaging requires an Apple Silicon Mac")


def sign(path, identity="-", *, executable=False, self_signed=False):
    args = ["codesign", "--force", "--sign", identity]
    if identity != "-" and not self_signed:
        args += ["--timestamp", "--options", "runtime"]
    if executable:
        args += ["--entitlements", str(ENTITLEMENTS)]
    subprocess.run([*args, str(path)], check=True, capture_output=True)


def patch_opencv(path):
    """Namespace the pinned wheel's Objective-C capture class, preserving offsets.

    ObsycFramework and cv2 both register CaptureDelegate. The class name and its
    symbol spellings have equal byte lengths after replacement; no instructions
    or Mach-O layout change. The original wheel stays hash-verified in cache.
    """
    original, replacement = b"CaptureDelegate", b"MPCaptureHelper"
    assert len(original) == len(replacement)
    data = path.read_bytes()
    count = data.count(original)
    if count != 22:
        raise ValueError(f"Unexpected pinned OpenCV capture symbols: {count}")
    path.write_bytes(data.replace(original, replacement))
    sign(path)
    return {"file": "python/lib/python3.12/site-packages/cv2/cv2.abi3.so",
            "change": "CaptureDelegate -> MPCaptureHelper", "occurrences": count,
            "original_sha256": hashlib.sha256(data).hexdigest(), "sha256": release.sha256(path)}


def update_records(site):
    """Keep installed wheel records valid after shared-SDK extraction/signing."""
    for record in site.glob("*.dist-info/RECORD"):
        with record.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        installed = []
        for relative, _, _ in rows:
            parts = relative.split("/")
            if len(parts) > 2 and parts[0].endswith(".data") and parts[1] in {"purelib", "platlib"}:
                relative = "/".join(parts[2:])
            path = site/relative
            if not path.is_file():
                continue
            if path == record:
                installed.append([relative, "", ""])
                continue
            digest = base64.urlsafe_b64encode(bytes.fromhex(release.sha256(path))).decode().rstrip("=")
            installed.append([relative, "sha256="+digest, str(path.stat().st_size)])
        with record.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(installed)


def prepare(output):
    native_host()
    lock = read_lock()
    release.verify_source()
    output = release.build_output(output)
    with tarfile.open(release.download(lock["python"]), "r:gz") as archive:
        archive.extractall(output, filter="data")
    site = output/"python/lib/python3.12/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(release.download(lock["obsycfw"])) as archive:
        for member in archive.infolist():
            name = member.filename
            if name.startswith("bin/") and name.endswith(".dylib"):
                release.extract_member(archive, member, output/"obsycfw", name[4:])
            elif name.startswith("share/ObsycAgentBinary/") and not member.is_dir():
                release.extract_member(archive, member, output/"obsycfw/ObsycAgentBinary", name[len("share/ObsycAgentBinary/"):])
            elif name == "LICENSE.md":
                release.extract_member(archive, member, output/"licenses", "ObsycFramework-LGPL-3.0.md")
    for wheel in lock["wheels"]:
        with zipfile.ZipFile(release.download(wheel)) as archive:
            for member in archive.infolist():
                name = member.filename
                if name.startswith("obsyc/bin/"):
                    continue  # one authoritative SDK shared by Python and Rust
                parts = name.split("/")
                if parts[0].endswith(".data"):
                    if len(parts) < 3 or parts[1] not in {"purelib", "platlib"}:
                        raise ValueError(f"Unsupported wheel data path: {name}")
                    name = "/".join(parts[2:])
                release.extract_member(archive, member, site, name)
    shutil.copytree(ROOT/"src/obsyc", site/"obsyc", ignore=release.runtime_ignored)
    for name in release.RUNTIME_DIRS:
        shutil.copytree(ROOT/name, output/name, ignore=release.runtime_ignored)
    release.write_cooking_names(output)
    shutil.copytree(ROOT/"licenses", output/"licenses", dirs_exist_ok=True)
    for name in ("interface.json", "LICENSE", "THIRD_PARTY_NOTICES.md", "CHANGELOG.md"):
        shutil.copy2(ROOT/name, output/name)
    interface = release.read_json(output/"interface.json")
    interface["agent"]["child_exec"] = "./python/bin/python3"
    (output/"interface.json").write_text(json.dumps(interface, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    shutil.copytree(ROOT/"docs", output/"docs", ignore=release.runtime_ignored, dirs_exist_ok=True)
    for name in ("README.md", "README.en.md"):
        destination = output/"docs"/Path(name).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, destination)
    patch = patch_opencv(site/"cv2/cv2.abi3.so")
    update_records(site)
    manifest = dict(lock, patches=[patch])
    (output/"runtime-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    integrity(output)
    verify_runtime(output)
    print(f"macOS runtime prepared: {output}", flush=True)
    return output


def integrity(runtime):
    files = {p.name: {"size": p.stat().st_size, "sha256": release.sha256(p)}
             for p in sorted((runtime/"obsycfw").glob("*.dylib"))}
    (runtime/"obsycfw/integrity.json").write_text(json.dumps({
        "schema_version": 1, "obsycfw_version": read_lock()["obsycfw_version"], "files": files}, indent=2)+"\n")


def verify_runtime(runtime):
    runtime = runtime.resolve()
    python = runtime/"python/bin/python3"
    lock = read_lock()
    checks = ["""
import importlib.metadata, json, os, platform, sys
import cv2, numpy, scipy, strenum, Quartz, AppKit, ApplicationServices
from obsyc.library import Library
from obsyc.resource import Resource
from obsyc.tasker import Tasker
expected = json.loads(sys.argv[1])
assert platform.machine() == 'arm64'
assert '.'.join(map(str, sys.version_info[:3])) == expected['python_version']
for wheel in expected['wheels']:
    assert importlib.metadata.version(wheel['package']).lstrip('v') == wheel['version'], wheel['package']
assert Library.version().lstrip('v') == expected['obsycfw_version']
Tasker.set_log_dir(os.path.join(os.environ['OBSYC_DATA_DIR'], 'debug'))
resource = Resource()
resource.use_cpu()
assert resource.post_bundle('resource').wait().succeeded
assert resource.post_bundle('resource/platforms/macos').wait().succeeded
print('Native SDK, OCR resources and pinned dependencies verified.')
""", """
import obsyc.agent.main, obsyc.mcp
print('Native Agent registrations verified; no game operations submitted.')
""", """
from pathlib import Path
import numpy as np
from obsyc.agent.ort_ctypes import create_ort_session
session = create_ort_session(Path('resource/model/fish/fish_det.onnx').read_bytes())
assert session is not None
result = session.run(np.zeros((1,3,384,640), dtype=np.float32))
assert result.shape == (1,6,5040), result.shape
session.close()
print('Bundled ONNX Runtime CPU inference verified.')
"""]
    with tempfile.TemporaryDirectory(prefix="obsyc-runtime-check-") as data:
        env = dict(os.environ, OBSYCFW_BINARY_PATH=str(runtime/"obsycfw"), OBSYC_DATA_DIR=data,
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        for code in checks:
            result = subprocess.run([str(python), "-B", "-c", code, json.dumps(lock)],
                                    cwd=runtime, env=env, capture_output=True, text=True, timeout=180)
            print(result.stdout, end="", flush=True)
            if result.returncode or "Class CaptureDelegate is implemented in both" in result.stderr:
                raise RuntimeError(f"macOS runtime check failed:\n{result.stderr}")


def is_macho(path):
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(4) in {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


def notarize(path, profile):
    result = subprocess.run(["xcrun", "notarytool", "submit", str(path),
                             "--keychain-profile", profile, "--wait", "--output-format", "json"],
                            check=True, capture_output=True, text=True)
    status = json.loads(result.stdout)
    if status.get("status") != "Accepted":
        raise RuntimeError(f"Apple notarization failed: {status}")


def package(runtime, executable, output, *, identity="-", notary_profile=None, self_signed=False, signing_key_pem=None):
    signing_key = signing_key_pem if signing_key_pem is not None else os.environ.get("INTEGRITY_SIGNING_KEY", "")
    native_host()
    if notary_profile and (identity == "-" or self_signed):
        raise ValueError("Notarization requires a Developer ID signing identity")
    runtime, executable = runtime.resolve(), executable.resolve()
    if not executable.is_file():
        raise ValueError("Build the native release client before packaging")
    verify_runtime(runtime)
    output = release.build_output(output)
    app = output/"Obsyc.app"
    resources = app/"Contents/Resources"
    resources.mkdir(parents=True)
    shutil.copytree(runtime, resources/"runtime", symlinks=True, ignore=release.runtime_ignored)
    (app/"Contents/MacOS").mkdir()
    shutil.copy2(executable, app/"Contents/MacOS/Obsyc")
    config = release.read_json(ROOT/"client/src-tauri/tauri.conf.json")
    bundle_version = release.expected_client_version(ROOT).split("-")[0]
    info = {"CFBundleName": "Obsyc", "CFBundleDisplayName": "Obsyc",
            "CFBundleIdentifier": config["identifier"], "CFBundleExecutable": "Obsyc",
            "CFBundlePackageType": "APPL", "CFBundleShortVersionString": bundle_version,
            "CFBundleVersion": bundle_version, "CFBundleIconFile": "Obsyc.icns",
            "LSMinimumSystemVersion": "14.0", "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication", "NSSupportsAutomaticGraphicsSwitching": True}
    info.update(plistlib.loads((ROOT/"client/src-tauri/Info.macos.plist").read_bytes()))
    (app/"Contents/Info.plist").write_bytes(plistlib.dumps(info))
    iconset = output/"Obsyc.iconset"
    iconset.mkdir()
    icon = ROOT/"client/src-tauri/icons/icon.png"
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
            subprocess.run(["sips", "-z", str(size*scale), str(size*scale), str(icon), "--out", str(iconset/name)], check=True, capture_output=True)
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(resources/"Obsyc.icns")], check=True)
    shutil.rmtree(iconset)
    release.collect_dependency_licenses(resources/"runtime")
    # Sign libraries and Python before sealing the outer bundle. No --deep signing.
    for path in sorted(app.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if is_macho(path):
            sign(path, identity, executable=path.name in {"Obsyc", "python3.12"}, self_signed=self_signed)
    installed = resources/"runtime"
    update_records(installed/"python/lib/python3.12/site-packages")
    manifest_path = installed/"runtime-manifest.json"
    manifest = release.read_json(manifest_path)
    for patch in manifest.get("patches", []):
        patch["sha256"] = release.sha256(installed/patch["file"])
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    integrity(resources/"runtime")
    # Contents/MacOS/Obsyc sits outside Contents/Resources/runtime and is sealed
    # by Apple bundle codesign + notarization right after manifest signing.
    _build_dir = str(ROOT / "build")
    if _build_dir not in sys.path:
        sys.path.insert(0, _build_dir)
    import integrity_manifest as gim
    gim.generate_and_sign(
        resources/"runtime",
        platform="macos-aarch64",
        version=release.read_json(ROOT/"interface.json")["version"],
        client_version=release.expected_client_version(ROOT),
        signing_key_pem=signing_key,
    )
    sign(app, identity, executable=True, self_signed=self_signed)
    verify_runtime(resources/"runtime")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    version = release.read_json(ROOT/"interface.json")["version"]
    stem = f"Obsyc-v{version}-macos-aarch64"
    archive = output/(stem+".zip")
    subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app), str(archive)], check=True)
    if notary_profile:
        notarize(archive, notary_profile)
        subprocess.run(["xcrun", "stapler", "staple", str(app)], check=True)
        subprocess.run(["xcrun", "stapler", "validate", str(app)], check=True)
        # ZIP cannot carry a ticket itself; rebuild it with the stapled app.
        archive.unlink()
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app), str(archive)], check=True)
    dmg_source = output/"dmg"
    dmg_source.mkdir()
    shutil.copytree(app, dmg_source/app.name, symlinks=True)
    (dmg_source/"Applications").symlink_to("/Applications")
    dmg = output/(stem+".dmg")
    subprocess.run(["hdiutil", "create", "-volname", "Obsyc", "-srcfolder", str(dmg_source), "-format", "UDZO", str(dmg)], check=True)
    if identity != "-":
        sign(dmg, identity, self_signed=self_signed)
    if notary_profile:
        notarize(dmg, notary_profile)
        subprocess.run(["xcrun", "stapler", "staple", str(dmg)], check=True)
        subprocess.run(["xcrun", "stapler", "validate", str(dmg)], check=True)
    subprocess.run(["hdiutil", "verify", str(dmg)], check=True)
    sums = output/(stem+"-SHA256SUMS.txt")
    sums.write_text("".join(f"{release.sha256(p)}  {p.name}\n" for p in (archive, dmg)), encoding="utf-8")
    print(f"macOS package verified: {app}\n{dmg}", flush=True)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--output", type=Path, default=ROOT/".build/macos/runtime")
    verify = sub.add_parser("verify")
    verify.add_argument("--runtime", type=Path, required=True)
    pack = sub.add_parser("package")
    pack.add_argument("--runtime", type=Path, default=ROOT/".build/macos/runtime")
    pack.add_argument("--executable", type=Path, default=ROOT/"client/src-tauri/target/release/mxu")
    pack.add_argument("--output", type=Path, default=ROOT/"artifacts/macos")
    pack.add_argument("--identity", default=os.environ.get("OBSYC_SIGNING_IDENTITY") or "-")
    pack.add_argument("--notary-profile", default=os.environ.get("OBSYC_NOTARY_PROFILE"))
    pack.add_argument(
        "--self-signed",
        action="store_true",
        default=os.environ.get("OBSYC_SIGNING_SELF_SIGNED", "").strip().lower() in {"1", "true", "yes"},
        help="Sign with a fixed self-signed certificate (omits --timestamp and hardened runtime flags).",
    )
    args = parser.parse_args()
    if args.action == "check":
        read_lock()
        release.verify_source()
    elif args.action == "prepare":
        prepare(args.output)
    elif args.action == "verify":
        verify_runtime(args.runtime)
    else:
        signing_key = os.environ.pop("INTEGRITY_SIGNING_KEY", "")
        package(
            args.runtime,
            args.executable,
            args.output,
            identity=args.identity,
            notary_profile=args.notary_profile,
            self_signed=args.self_signed,
            signing_key_pem=signing_key,
        )


if __name__ == "__main__":
    main()
