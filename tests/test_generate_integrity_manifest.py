from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BUILD_DIR = Path(__file__).resolve().parent.parent / "build"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

import integrity_manifest as gim  # noqa: E402


def _make_stage(tmp_path: Path, platform: str = "windows-x86_64") -> Path:
    root = tmp_path / "stage"
    (root / "tasks").mkdir(parents=True)
    (root / "options").mkdir(parents=True)
    (root / "resource" / "pipeline").mkdir(parents=True)
    (root / "resource" / "image").mkdir(parents=True)
    (root / "obsycfw").mkdir(parents=True)
    (root / "ai").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    (root / "licenses").mkdir(parents=True)
    # Runtime-mutable top-level directories (must be excluded)
    for d in ("config", "cache", "logs", "debug", "debug_exports", "assets", "exports", "screenshots"):
        (root / d).mkdir(parents=True)
        (root / d / "runtime.dat").write_text("mutable\n", encoding="utf-8")

    site_packages = (
        root / "python" / "Lib" / "site-packages"
        if platform.startswith("windows")
        else root / "python" / "lib" / "python3.12" / "site-packages"
    )
    pkg = site_packages / "obsyc"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "config").mkdir(parents=True)
    (pkg / "agent.py").write_text("print('ok')\n", encoding="utf-8")
    (pkg / "config" / "defaults.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "__pycache__" / "agent.cpython-312.pyc").write_bytes(b"\x00\x01")

    # Third-party wheel + dist-info/licenses inside site-packages (must enter Tier 2, NOT be skipped)
    (site_packages / "numpy" / "core").mkdir(parents=True)
    (site_packages / "numpy" / "core" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
    (site_packages / "obsycfw-5.0.dist-info" / "licenses").mkdir(parents=True)
    (site_packages / "obsycfw-5.0.dist-info" / "licenses" / "LICENSE.md").write_text("LGPL\n", encoding="utf-8")

    if platform.startswith("windows"):
        (root / "python" / "python312._pth").write_text("python312.zip\n.\nLib/site-packages\n", encoding="utf-8")
        (root / "python" / "python312.zip").write_bytes(b"PK\x05\x06")

    (root / "interface.json").write_text('{"version":"1.0.0"}\n', encoding="utf-8")
    (root / "tasks" / "main.json").write_text("{}\n", encoding="utf-8")
    (root / "options" / "Runtime.json").write_text("{}\n", encoding="utf-8")
    (root / "resource" / "pipeline" / "core.json").write_text("{}\n", encoding="utf-8")
    (root / "resource" / "image" / "icon.png").write_bytes(b"\x89PNG\r\n")
    (root / "obsycfw" / "integrity.json").write_text("{}\n", encoding="utf-8")
    (root / "obsycfw" / "libobsyc.so").write_bytes(b"ELF")
    (root / "ai" / "mcp_server.py").write_text("pass\n", encoding="utf-8")
    (root / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (root / "licenses" / "LICENSE.md").write_text("AGPL\n", encoding="utf-8")
    if platform.startswith("windows"):
        (root / "Obsyc.exe").write_bytes(b"MZ")
    elif platform.startswith("linux"):
        (root / "Obsyc").write_bytes(b"\x7fELF")
    (root / "Uninstall.exe").write_bytes(b"UNINST")
    (root / "Desktop.INI").write_text("[.ShellClassInfo]\n", encoding="utf-8")
    (site_packages / "bundled.pth").write_text("./extra\n", encoding="utf-8")
    # Bare bytecode outside __pycache__ is loadable by CPython and must stay covered.
    (site_packages / "evil.pyc").write_bytes(b"\x00\x01")
    return root


def test_build_manifest_option_b_tiers_and_blacklist(tmp_path: Path):
    root = _make_stage(tmp_path, "windows-x86_64")
    manifest = gim.build_manifest(
        root,
        platform="windows-x86_64",
        version="1.0.0",
        client_version="2.7.1-obsyc.29",
        commit="abc1234",
    )
    assert manifest["schema_version"] == 1
    assert manifest["hash_alg"] == "sha256"

    # Tier 1 core + nested obsyc/config + python312._pth + ai/mcp_server.py
    assert "interface.json" in manifest["tier1"]
    assert "tasks/main.json" in manifest["tier1"]
    assert "options/Runtime.json" in manifest["tier1"]
    assert "resource/pipeline/core.json" in manifest["tier1"]
    assert "obsycfw/integrity.json" in manifest["tier1"]
    assert "ai/mcp_server.py" in manifest["tier1"]
    assert "python/python312._pth" in manifest["tier1"]
    assert "python/Lib/site-packages/obsyc/agent.py" in manifest["tier1"]
    assert "python/Lib/site-packages/obsyc/config/defaults.py" in manifest["tier1"]
    assert not any("__pycache__" in k or k.endswith(".pyc") for k in manifest["tier1"])

    # Tier 2 full-package coverage (including python stdlib/wheels, docs, licenses, dist-info/licenses)
    assert "Obsyc.exe" in manifest["tier2"]
    assert "resource/image/icon.png" in manifest["tier2"]
    assert "obsycfw/libobsyc.so" in manifest["tier2"]
    assert "python/python312.zip" in manifest["tier2"]
    assert "python/Lib/site-packages/numpy/core/__init__.py" in manifest["tier2"]
    assert "python/Lib/site-packages/obsycfw-5.0.dist-info/licenses/LICENSE.md" in manifest["tier2"]
    assert "docs/guide.md" in manifest["tier2"]
    assert "licenses/LICENSE.md" in manifest["tier2"]

    # Verified top-level runtime-mutable blacklist & ignored files
    assert "Uninstall.exe" not in manifest["tier2"]
    assert "Desktop.INI" not in manifest["tier2"]
    assert "python/Lib/site-packages/bundled.pth" in manifest["tier1"]
    assert "python/Lib/site-packages/evil.pyc" in manifest["tier2"]
    for excluded in ("config/", "cache/", "logs/", "debug/", "debug_exports/", "assets/", "exports/", "screenshots/"):
        assert not any(k.startswith(excluded) for k in manifest["tier2"]), f"Unexpected {excluded} in tier2"

    # Non-recursive site-packages watcher + native extension watcher on obsyc
    watched_by_dir = {w["dir"]: w for w in manifest["watched_dirs"]}
    assert watched_by_dir["python/Lib/site-packages"]["recursive"] is False
    assert "pth" in watched_by_dir["python/Lib/site-packages"]["extensions"]
    assert "pyc" in watched_by_dir["python/Lib/site-packages"]["extensions"]
    assert "sitecustomize.py" in watched_by_dir["python/Lib/site-packages"]["filenames"]
    assert "pyd" in watched_by_dir["python/Lib/site-packages/obsyc"]["extensions"]
    assert "so" in watched_by_dir["python/Lib/site-packages/obsyc"]["extensions"]
    assert watched_by_dir["python"]["recursive"] is False
    assert watched_by_dir["python/Lib"]["recursive"] is False
    assert "sitecustomize.py" in watched_by_dir["python/Lib"]["filenames"]


def test_generate_and_sign_with_openssl3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    openssl = gim.resolve_openssl3()
    if openssl is None:
        pytest.skip("OpenSSL 3 not available")

    priv_path = tmp_path / "ed25519_priv.pem"
    pub_path = tmp_path / "ed25519_pub.pem"
    subprocess.run([openssl, "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)], check=True)
    subprocess.run([openssl, "pkey", "-in", str(priv_path), "-pubout", "-out", str(pub_path)], check=True)

    root = _make_stage(tmp_path, "linux-x86_64")
    monkeypatch.setenv("INTEGRITY_SIGNING_KEY", priv_path.read_text(encoding="utf-8"))

    manifest_path, sig_path = gim.generate_and_sign(
        root,
        platform="linux-x86_64",
        version="1.0.0",
        client_version="2.7.1-obsyc.29",
        commit="deadbeef",
        require_signature=True,
        verify_embedded_pubkey=False,
    )
    assert manifest_path.is_file()
    assert sig_path is not None and sig_path.is_file()
    assert len(sig_path.read_bytes()) == 64

    payload_path = tmp_path / "verify_payload.bin"
    payload_path.write_bytes(gim.DOMAIN_PREFIX + manifest_path.read_bytes())
    verify = subprocess.run(
        [
            openssl,
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            str(pub_path),
            "-rawin",
            "-in",
            str(payload_path),
            "-sigfile",
            str(sig_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify.returncode == 0, verify.stderr

    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert parsed["platform"] == "linux-x86_64"


def test_generate_without_key_skips_or_fails_when_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("INTEGRITY_SIGNING_KEY", raising=False)
    monkeypatch.delenv("OBSYC_REQUIRE_INTEGRITY_SIGNATURE", raising=False)
    root = _make_stage(tmp_path)

    manifest_path, sig_path = gim.generate_and_sign(
        root,
        platform="windows-x86_64",
        version="1.0.0",
        client_version="2.7.1-obsyc.29",
    )
    assert manifest_path.is_file()
    assert sig_path is None
    assert not (root / gim.SIGNATURE_FILENAME).exists()

    with pytest.raises(RuntimeError, match="INTEGRITY_SIGNING_KEY"):
        gim.generate_and_sign(
            root,
            platform="windows-x86_64",
            version="1.0.0",
            client_version="2.7.1-obsyc.29",
            require_signature=True,
        )


def test_symlinks_are_recorded_and_escaping_symlinks_rejected(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("symlink test requires POSIX")
    stage = _make_stage(tmp_path / "stage", "linux-x86_64")
    bin_dir = stage / "python" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "python3.12").write_bytes(b"\x7fELFpy")
    (bin_dir / "python3").symlink_to("python3.12")

    manifest = gim.build_manifest(
        stage,
        platform="linux-x86_64",
        version="0.2.6-beta.7",
        client_version="2.7.1-obsyc.29",
        commit="abc123def456",
    )
    assert manifest["symlinks"]["python/bin/python3"] == "python3.12"
    assert "python/bin/python3" not in manifest["tier1"]
    assert "python/bin/python3" not in manifest["tier2"]

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"evil")
    (bin_dir / "evil_link").symlink_to(os.path.relpath(outside, bin_dir))
    with pytest.raises(ValueError, match="escapes release root"):
        gim.build_manifest(
            stage,
            platform="linux-x86_64",
            version="0.2.6-beta.7",
            client_version="2.7.1-obsyc.29",
            commit="abc123def456",
        )


def test_strict_validation_rejects_missing_core_files(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path / "stage", "windows-x86_64")
    (stage / "interface.json").unlink()
    with pytest.raises(ValueError, match="interface.json"):
        gim.build_manifest(
            stage,
            platform="windows-x86_64",
            version="0.2.6-beta.7",
            client_version="2.7.1-obsyc.29",
            commit="abc123def456",
        )

    manifest = gim.build_manifest(
        stage,
        platform="windows-x86_64",
        version="0.2.6-beta.7",
        client_version="2.7.1-obsyc.29",
        commit="abc123def456",
        strict=False,
    )
    assert "interface.json" not in manifest["tier1"]


def test_signing_key_embedded_pubkey_self_check(tmp_path: Path) -> None:
    openssl = gim.resolve_openssl3()
    if openssl is None:
        pytest.skip("OpenSSL 3 not available")

    priv_path = tmp_path / "ed25519_priv.pem"
    subprocess.run([openssl, "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)], check=True)
    key_pem = priv_path.read_text(encoding="utf-8")
    derived = gim.derive_ed25519_public_key(key_pem, openssl_bin=openssl)
    assert len(derived) == 32

    zero_rs = tmp_path / "zero_integrity.rs"
    zero_rs.write_text("const OFFICIAL_PUBLIC_KEY: [u8; 32] = [0u8; 32];\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="all-zero placeholder"):
        gim.verify_signing_key_matches_embedded(key_pem, integrity_rs_path=zero_rs, openssl_bin=openssl)

    wrong_bytes = ", ".join(f"0x{(b ^ 0xFF):02x}" for b in derived)
    mismatch_rs = tmp_path / "mismatch_integrity.rs"
    mismatch_rs.write_text(f"const OFFICIAL_PUBLIC_KEY: [u8; 32] = [{wrong_bytes}];\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match"):
        gim.verify_signing_key_matches_embedded(key_pem, integrity_rs_path=mismatch_rs, openssl_bin=openssl)

    match_bytes = ", ".join(f"0x{b:02x}" for b in derived)
    match_rs = tmp_path / "match_integrity.rs"
    match_rs.write_text(f"const OFFICIAL_PUBLIC_KEY: [u8; 32] = [{match_bytes}];\n", encoding="utf-8")
    gim.verify_signing_key_matches_embedded(key_pem, integrity_rs_path=match_rs, openssl_bin=openssl)


def test_archive_coverage_assertion_and_obsyc_pyc_watcher(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path / "stage", "windows-x86_64")
    (stage / "python" / "Lib" / "site-packages" / "obsyc" / "bare.pyc").write_bytes(b"pyc")
    manifest_path, _ = gim.generate_and_sign(
        stage,
        platform="windows-x86_64",
        version="0.2.6-beta.7",
        client_version="2.7.1-obsyc.29",
        commit="abc123def456",
        signing_key_pem="",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    watched_by_dir = {w["dir"]: w for w in manifest["watched_dirs"]}
    assert "pyc" in watched_by_dir["python/Lib/site-packages/obsyc"]["extensions"]
    assert "pyo" in watched_by_dir["python/Lib/site-packages/obsyc"]["extensions"]

    all_rels = {
        gim.MANIFEST_FILENAME,
        *manifest["tier1"].keys(),
        *manifest["tier2"].keys(),
        *manifest["symlinks"].keys(),
    }
    gim.assert_archive_covers_manifest(manifest_path, all_rels)
    with pytest.raises(RuntimeError, match="missing 1 manifest-tracked"):
        gim.assert_archive_covers_manifest(
            manifest_path,
            all_rels - {"python/Lib/site-packages/obsyc/bare.pyc"},
        )


def test_resolve_git_commit_prefers_head_and_rel_path_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_SHA", "ffffffffffffffffffffffffffffffffffffffff")
    repo_root = Path(__file__).resolve().parent.parent
    commit = gim.resolve_git_commit(repo_root)
    assert commit != "ffffffffffff" and len(commit) >= 7

    for bad in ("", "a:b", "a\\b", "a//b", "/abs", "dir/", "../escape", "a/./b"):
        with pytest.raises(ValueError, match="Invalid manifest relative path"):
            gim._validate_rel_path(bad)


def test_dist_watched_dir_and_rust_u8_literal_parsing(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path / "stage", "windows-x86_64")
    manifest = gim.build_manifest(
        stage,
        platform="windows-x86_64",
        version="0.2.6-beta.7",
        client_version="2.7.1-obsyc.29",
        commit="abc123def456",
    )
    watched_by_dir = {w["dir"]: w for w in manifest["watched_dirs"]}
    assert watched_by_dir["dist"]["recursive"] is True
    assert {"html", "js"}.issubset(set(watched_by_dir["dist"]["extensions"]))

    sample = ["08", "00", "0x12_u8", "0b101_u8", "0o7_u8"] + ["1"] * 27
    rs = tmp_path / "sample_integrity.rs"
    rs.write_text(f"const OFFICIAL_PUBLIC_KEY: [u8; 32] = [{', '.join(sample)}];\n", encoding="utf-8")
    parsed = gim.parse_embedded_public_key(rs)
    assert list(parsed[:5]) == [8, 0, 0x12, 5, 7]
    assert len(parsed) == 32


def test_is_openssl3_accepts_openssl_3_and_4_and_rejects_older_or_libressl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeProc:
        def __init__(self, stdout: str, returncode: int = 0) -> None:
            self.stdout = stdout
            self.returncode = returncode

    for output, expected in [
        ("OpenSSL 3.0.18 30 Sep 2025\n", True),
        ("OpenSSL 4.0.0 15 Apr 2026\n", True),
        ("OpenSSL 1.1.1w 11 Sep 2023\n", False),
        ("LibreSSL 3.3.6\n", False),
    ]:
        monkeypatch.setattr(
            gim.subprocess,
            "run",
            lambda *args, _out=output, **kwargs: _FakeProc(_out),
        )
        assert gim._is_openssl3("openssl") is expected
