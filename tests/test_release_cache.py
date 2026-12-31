from __future__ import annotations

import io
import json
import os
from itertools import takewhile
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import release

ROOT = Path(__file__).resolve().parents[1]


class ReleaseCacheTests(unittest.TestCase):
    def _make_fake_licenses(self, base: Path) -> Path:
        licenses = base / "licenses" / "dependencies"
        notice_path = licenses / "cargo" / "demo@1.0.0" / "LICENSE"
        notice_path.parent.mkdir(parents=True, exist_ok=True)
        notice_path.write_text("MIT License\n", encoding="utf-8")
        index = [
            {
                "ecosystem": "cargo",
                "package": "demo",
                "version": "1.0.0",
                "declared_license": "MIT",
                "notices": ["licenses/dependencies/cargo/demo@1.0.0/LICENSE"],
            }
        ]
        (licenses / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        return licenses

    def test_save_and_validate_client_cache_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "mxu.exe"
            exe.with_name("obsycd.exe").write_bytes(b"MZ-daemon")
            exe.write_bytes(b"MZ-fake-desktop-client")
            licenses = self._make_fake_licenses(root / "stage")
            cache_dir = root / "client-cache"

            release.save_client_cache(cache_dir, exe, licenses)
            cached_exe, cached_licenses = release.validate_client_cache(cache_dir)
            self.assertEqual(cached_exe.with_name("obsycd.exe").read_bytes(), b"MZ-daemon")

            self.assertEqual(cached_exe.read_bytes(), b"MZ-fake-desktop-client")
            self.assertTrue((cached_licenses / "index.json").is_file())
            self.assertTrue((cached_licenses / "cargo/demo@1.0.0/LICENSE").is_file())

    def test_validate_client_cache_rejects_missing_or_version_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "mxu.exe"
            exe.with_name("obsycd.exe").write_bytes(b"MZ-daemon")
            exe.write_bytes(b"MZ-original")
            licenses = self._make_fake_licenses(root / "stage")
            cache_dir = root / "client-cache"
            release.save_client_cache(cache_dir, exe, licenses)

            meta_path = cache_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["client_version"] = "0.0.0-stale"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                release.validate_client_cache(cache_dir)

            release.save_client_cache(cache_dir, exe, licenses)
            (cache_dir / "mxu.exe").unlink()
            with self.assertRaisesRegex(ValueError, "missing mxu.exe"):
                release.validate_client_cache(cache_dir)

    def test_validate_client_cache_rejects_modified_compile_time_embedded_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            (fake_root / "client").mkdir(parents=True)
            (fake_root / "client/package.json").write_text('{"version":"1.0.0"}\n', encoding="utf-8")
            embedded = dict.fromkeys(release.CLIENT_EMBEDDED_INPUTS, ("5", "6"))
            for rel, (initial, _) in embedded.items():
                path = fake_root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(initial, encoding="utf-8")

            exe = Path(tmp) / "mxu.exe"
            exe.with_name("obsycd.exe").write_bytes(b"MZ-daemon")
            exe.write_bytes(b"MZ-embedded-test")
            licenses = self._make_fake_licenses(Path(tmp) / "stage")
            cache_dir = Path(tmp) / "client-cache"

            with mock.patch.object(release, "ROOT", fake_root):
                for rel, (_, changed) in embedded.items():
                    with self.subTest(path=rel):
                        release.save_client_cache(cache_dir, exe, licenses)
                        release.validate_client_cache(cache_dir)
                        (fake_root / rel).write_text(changed, encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "embedded input"):
                            release.validate_client_cache(cache_dir)

    def test_embedded_inputs_trigger_client_rebuild_and_rust_ci(self):
        import publish_release

        workflows = ROOT / ".github/workflows"
        build = (workflows / "build-windows.yml").read_text(encoding="utf-8")
        key = next(line for line in build.splitlines() if line.lstrip().startswith("key: client-prebuilt-"))
        hashed = key.split("hashFiles(", 1)[1].split(")", 1)[0]
        ci = (workflows / "ci.yml").read_text(encoding="utf-8")
        paths = ci.split("filters: |", 1)[1].split("rust:\n", 1)[1].splitlines()
        rust = {line.strip() for line in takewhile(lambda line: line.lstrip().startswith("- "), paths)}
        for rel in release.CLIENT_EMBEDDED_INPUTS:
            with self.subTest(path=rel):
                self.assertIn(f"'{rel}'", hashed)
                self.assertIn(rel, publish_release.CLIENT_CHANGE_PATHS)
                self.assertIn(f"- '{rel}'", rust)

    def test_collect_dependency_licenses_supports_compressed_crate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            # Fake npm pnpm store layout
            npm_pkg = fake_root / "client/node_modules/.pnpm/demo-js@1.0.0/node_modules/demo-js"
            npm_pkg.mkdir(parents=True, exist_ok=True)
            (npm_pkg / "package.json").write_text(
                json.dumps({"name": "demo-js", "version": "1.0.0", "license": "MIT"}),
                encoding="utf-8",
            )
            (npm_pkg / "LICENSE").write_text("JS MIT\n", encoding="utf-8")

            # Fake Cargo.lock
            cargo_lock = fake_root / "client/src-tauri/Cargo.lock"
            cargo_lock.parent.mkdir(parents=True, exist_ok=True)
            cargo_lock.write_text(
                '[[package]]\nname = "demo-crate"\nversion = "2.3.4"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n',
                encoding="utf-8",
            )

            # Fake CARGO_HOME with ONLY registry/cache/*.crate (no registry/src, matching rust-cache)
            cargo_home = Path(tmp) / "cargo_home"
            crate_file = cargo_home / "registry/cache/index.crates.io-123/demo-crate-2.3.4.crate"
            crate_file.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(crate_file, "w:gz") as archive:
                for rel_name, payload in (
                    ("demo-crate-2.3.4/Cargo.toml", b'[package]\nname = "demo-crate"\nversion = "2.3.4"\nlicense = "Apache-2.0"\n'),
                    ("demo-crate-2.3.4/LICENSE-APACHE", b"Apache 2.0 License\n"),
                    ("demo-crate-2.3.4/tests/LICENSE-IGNORED", b"Should be skipped\n"),
                ):
                    info = tarfile.TarInfo(name=rel_name)
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))

            output = Path(tmp) / "stage"
            output.mkdir()
            with mock.patch.object(release, "ROOT", fake_root), mock.patch.dict(
                os.environ, {"CARGO_HOME": str(cargo_home)}
            ):
                release.collect_dependency_licenses(output)

            index = json.loads((output / "licenses/dependencies/index.json").read_text(encoding="utf-8"))
            by_key = {(item["ecosystem"], item["package"]): item for item in index}
            self.assertIn(("npm", "demo-js"), by_key)
            self.assertIn(("cargo", "demo-crate"), by_key)
            self.assertEqual(by_key[("cargo", "demo-crate")]["declared_license"], "Apache-2.0")
            self.assertEqual(
                by_key[("cargo", "demo-crate")]["notices"],
                ["licenses/dependencies/cargo/demo-crate@2.3.4/LICENSE-APACHE"],
            )
            self.assertTrue((output / "licenses/dependencies/cargo/demo-crate@2.3.4/LICENSE-APACHE").is_file())
            self.assertFalse((output / "licenses/dependencies/cargo/demo-crate@2.3.4/tests/LICENSE-IGNORED").exists())

    def test_build_output_clean_replaces_existing_subdir_and_rejects_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            target = fake_root / ".build" / "runtime"
            (target / "stale.txt").parent.mkdir(parents=True, exist_ok=True)
            (target / "stale.txt").write_text("old", encoding="utf-8")

            with mock.patch.object(release, "ROOT", fake_root):
                with self.assertRaisesRegex(ValueError, "not empty"):
                    release.build_output(target)
                self.assertEqual(release.build_output(target, clean=True), target.resolve())
                self.assertFalse((target / "stale.txt").exists())
                with self.assertRaisesRegex(ValueError, "subdirectory"):
                    release.build_output(fake_root / "outside", clean=True)

    def test_package_cleans_up_staging_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            fake_root.mkdir(parents=True, exist_ok=True)
            (fake_root / "interface.json").write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
            exe = fake_root / "mxu.exe"
            exe.with_name("obsycd.exe").write_bytes(b"MZ-daemon")
            exe.write_bytes(b"MZ")
            stages: list[Path] = []

            def fake_prepare(output: Path, *, verify: bool = True, clean: bool = False) -> Path:
                output.mkdir(parents=True, exist_ok=True)
                stages.append(output)
                return output

            with (
                mock.patch.object(release, "ROOT", fake_root),
                mock.patch.object(release, "verify_source", return_value=[]),
                mock.patch.object(release, "prepare", side_effect=fake_prepare),
                mock.patch.object(release, "collect_dependency_licenses", side_effect=RuntimeError("boom")),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    release.package(exe, installer_mode="skip")

            self.assertEqual(len(stages), 1)
            self.assertFalse(stages[0].exists())

    def test_is_local_helper_allows_root_agents_md_and_filters_personal_overrides(self):
        fake_root = Path("/repo")
        self.assertFalse(release.is_local_helper(fake_root / "AGENTS.md", root=fake_root))
        self.assertFalse(release.is_local_helper(fake_root / "ai/skills/obsyc-setup/SKILL.md", root=fake_root))
        self.assertTrue(release.is_local_helper(fake_root / "AGENTS.override.md", root=fake_root))
        self.assertTrue(release.is_local_helper(fake_root / "AGENTS.local.md", root=fake_root))
        self.assertTrue(release.is_local_helper(fake_root / "docs/AGENTS.md", root=fake_root))
        self.assertTrue(release.is_local_helper(fake_root / "CLAUDE.md", root=fake_root))
        self.assertTrue(release.is_local_helper(fake_root / ".cursor/rules", root=fake_root))


if __name__ == "__main__":
    unittest.main()
