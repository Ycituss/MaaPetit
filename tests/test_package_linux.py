"""Offline unit tests for shared wheel staging and scripts/package_linux.py helpers."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import package_linux
import release


class TestPackageLinuxHelpers(unittest.TestCase):
    @unittest.skipUnless(
        sys.platform == "linux" and shutil.which("cc") and shutil.which("strip"),
        "requires Linux, a C compiler and binutils",
    )
    def test_package_strips_only_staged_debug_info_before_hashing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="linux package ") as tmp:
            root = Path(tmp)
            stage = root / "stage"
            for name in (
                "interface.json", "tasks/a.json", "options/a.json", "resource/pipeline/a.json",
                "python/lib/python3.12/site-packages/obsyc/__init__.py",
            ):
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                (stage / name).touch()

            executable = root / "mxu"
            subprocess.run(
                ["cc", "-g", "-x", "c", "-o", executable, "-"],
                input=b"int main(void) { return 0; }\n", check=True,
            )
            shutil.copy2(executable, root / "obsycd")
            original = executable.read_bytes()
            self.assertIn(b".debug_info\0", original)

            with (
                patch.object(release, "verify_source"),
                patch.object(package_linux, "prepare_linux_runtime", return_value=stage),
                patch.object(release, "collect_dependency_licenses"),
                patch.object(package_linux, "verify_tarball_relocatable"),
            ):
                archive, _ = package_linux.package_linux(executable, output_dir=root, signing_key_pem="")

            unpacked = root / "unpacked"
            with tarfile.open(archive) as tar:
                tar.extractall(unpacked, filter="data")
            manifest = json.loads((unpacked / "integrity-manifest.json").read_bytes())
            for source, name in ((executable, "Obsyc"), (root / "obsycd", "obsycd")):
                with self.subTest(name=name):
                    self.assertEqual(source.read_bytes(), original)
                    binary = unpacked / name
                    data = binary.read_bytes()
                    self.assertNotIn(b".debug_info\0", data)
                    self.assertIn(b".symtab\0", data)
                    self.assertEqual(binary.stat().st_mode & 0o777, 0o755)
                    self.assertEqual(manifest["tier2"][name]["sha256"], release.sha256(binary))

    def test_stage_obsycfw_from_wheels_moves_libs_agent_binary_and_license(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = root / "site-packages"
            (site / "obsyc/bin/plugins").mkdir(parents=True)
            (site / "obsyc/bin/libObsycFramework.so").write_bytes(b"fake-so")
            (site / "obsyc/bin/libonnxruntime.so.1").write_bytes(b"fake-ort")
            (site / "obsyc/bin/plugins/ObsycPluginDemo.dll").write_bytes(b"demo")
            (site / "ObsycAgentBinary").mkdir(parents=True)
            (site / "ObsycAgentBinary/agent_bin").write_bytes(b"bin-data")
            (site / "obsycfw-5.14.2.dist-info/licenses").mkdir(parents=True)
            (site / "obsycfw-5.14.2.dist-info/licenses/LICENSE.md").write_bytes(b"LGPL-3.0")

            out = root / "stage"
            release.stage_obsycfw_from_wheels(site, out, "5.14.2")

            self.assertFalse((site / "obsyc/bin").exists())
            self.assertFalse((site / "ObsycAgentBinary").exists())
            self.assertFalse((out / "obsycfw/plugins").exists())
            self.assertEqual((out / "obsycfw/libObsycFramework.so").read_bytes(), b"fake-so")
            self.assertEqual((out / "obsycfw/libonnxruntime.so.1").read_bytes(), b"fake-ort")
            self.assertEqual((out / "obsycfw/ObsycAgentBinary/agent_bin").read_bytes(), b"bin-data")
            self.assertEqual((out / "licenses/ObsycFramework-LGPL-3.0.md").read_bytes(), b"LGPL-3.0")
            integrity = json.loads((out / "obsycfw/integrity.json").read_text(encoding="utf-8"))
            self.assertEqual(integrity["obsycfw_version"], "5.14.2")
            self.assertEqual(sorted(integrity["files"]), ["libObsycFramework.so", "libonnxruntime.so.1"])

    def test_stage_obsycfw_from_wheels_requires_license_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = root / "site-packages"
            (site / "obsyc/bin").mkdir(parents=True)
            (site / "obsyc/bin/libObsycFramework.so").write_bytes(b"fake-so")
            with self.assertRaises(FileNotFoundError):
                release.stage_obsycfw_from_wheels(site, root / "stage", "5.14.2")

    def test_collect_tar_entries_and_write_tar_gz_excludes_runtime_junk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stage = root / "stage"
            (stage / "agent/__pycache__").mkdir(parents=True)
            (stage / "debug").mkdir(parents=True)
            (stage / "debug_exports").mkdir(parents=True)
            (stage / "cache").mkdir(parents=True)
            (stage / "screenshots/fishing").mkdir(parents=True)
            (stage / "obsycfw").mkdir(parents=True)

            (stage / "Obsyc").write_bytes(b"elf")
            (stage / "Obsyc.sh").write_text(package_linux.LAUNCHER_SCRIPT, encoding="utf-8", newline="\n")
            (stage / "interface.json").write_text('{"version": "0.2.5-beta.1"}', encoding="utf-8")
            (stage / "agent/main.py").write_text("print('ok')\n", encoding="utf-8")
            (stage / "agent/__pycache__/main.cpython-312.pyc").write_bytes(b"pyc")
            (stage / "debug/obsyc.log").write_text("log", encoding="utf-8")
            (stage / "debug_exports/bundle.zip").write_bytes(b"zip")
            (stage / "cache/tmp.dat").write_text("tmp", encoding="utf-8")
            (stage / "screenshots/fishing/shot.png").write_bytes(b"png")
            (stage / "obsycfw/libObsycFramework.so").write_bytes(b"so")

            entries = package_linux.collect_tar_entries(stage)
            rel_names = [p.relative_to(stage).as_posix() for p in entries]
            self.assertEqual(
                rel_names,
                ["Obsyc", "Obsyc.sh", "agent/main.py", "interface.json", "obsycfw/libObsycFramework.so"],
            )

            tar_path = root / "artifacts/Obsyc-v0.2.5-beta.1-linux-x86_64.tar.gz"
            package_linux.write_tar_gz(tar_path, entries, stage)
            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r:gz") as tar:
                members = tar.getnames()
                self.assertEqual(sorted(members), rel_names)
                for member in tar.getmembers():
                    self.assertEqual(member.uid, 0)
                    self.assertEqual(member.gid, 0)


if __name__ == "__main__":
    unittest.main()
