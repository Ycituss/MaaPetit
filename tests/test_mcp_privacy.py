from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from obsyc import mcp as mcp_server
from obsyc.mcp import config_store, shared


class McpPasswordAndBackupPathTests(unittest.TestCase):
    def test_backup_checks_password_definitions_before_creating_or_rotating_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "config.json"
            backups = root / "ai-backups"
            backups.mkdir()
            history = backups / "mxu-Obsyc-old.json"
            history.write_bytes(b"{}")
            fields = {"star_code": "synthetic", "author_name": "sample"}
            option = {"type": "input", "values": fields, "encryptedValues": {"star_code": "enc:v2:kept"}}
            options = {"ShopItemScan_PublishIdentity": option}
            instance = {"tasks": [{"optionValues": options}]}
            with mock.patch.multiple(shared, DATA_DIR=root, CONFIG=path, BACKUPS=backups, MAX_BACKUPS=1):
                for original in (
                    {"globalOptionValues": options},
                    {"globalOptionValues": {"StarVisit_Code": {"values": {"star_code": "legacy"}}}},
                    {"globalOptionValues": {"RemovedOption": option}},
                    {"instances": [instance]},
                    {"recentlyClosed": [instance]},
                ):
                    with self.subTest(scope=next(iter(original))):
                        path.write_bytes(json.dumps(original).encode())
                        before = path.read_bytes()
                        with self.assertRaisesRegex(mcp_server.ToolError, "桌面端"):
                            mcp_server.save_config({})
                        self.assertEqual(path.read_bytes(), before)
                        self.assertEqual(list(backups.iterdir()), [history])
                        self.assertEqual(history.read_bytes(), b"{}")
                opaque = {"settings": {"externalNotification": {"configs": [
                    {"type": "future", "optionValues": {"StarVisit_Code": {"values": {"star_code": "extension"}}}}
                ]}}}
                path.write_bytes(json.dumps(opaque).encode())
                snapshot = root / mcp_server.save_config(opaque)
                self.assertEqual(json.loads(snapshot.read_bytes()), opaque)
                fields["star_code"] = ""
                safe = {"instances": [instance]}
                path.write_bytes(json.dumps(safe).encode())
                backup = root / mcp_server.save_config(safe)
                self.assertEqual(json.loads(backup.read_bytes()), safe)

    def test_get_task_options_redacts_password_fields_and_strips_encrypted_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "mxu-Obsyc.json"
            cfg_data = {
                "settings": {"setupVersion": "0.2.6"},
                "instances": [{
                    "id": "default",
                    "name": "默认配置",
                    "tasks": [
                        {
                            "id": "t1",
                            "taskName": "shop_item_scan",
                            "enabled": True,
                            "optionValues": {
                                "ShopItemScan_PublishIdentity": {
                                    "type": "input",
                                    "values": {
                                        "author_name": "Alice",
                                        "star_code": "",
                                        "author_uid": "123456789",
                                    },
                                    "encryptedValues": {
                                        "star_code": "enc:v2:super_secret_ciphertext",
                                    },
                                },
                            },
                        },
                        {
                            "id": "t2",
                            "taskName": "star_visit",
                            "enabled": True,
                            "optionValues": {
                                "StarVisit_Code": {
                                    "type": "input",
                                    "values": {"star_code": "AB12CD34"},
                                },
                            },
                        },
                    ],
                }],
            }
            cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

            with mock.patch.object(shared, "CONFIG", cfg_path):
                shop_res = mcp_server.get_task_options({"task": "shop_item_scan", "page": "默认配置"})
                visit_res = mcp_server.get_task_options({"task": "star_visit", "page": "默认配置"})

            shop_opt = next(opt for opt in shop_res["options"] if opt["key"] == "ShopItemScan_PublishIdentity")
            star_field = next(field for field in shop_opt["fields"] if field["name"] == "star_code")
            self.assertTrue(star_field.get("password"))

            current_identity = shop_res["current"]["ShopItemScan_PublishIdentity"]
            self.assertNotIn("encryptedValues", current_identity)
            self.assertNotIn("enc:v2:", json.dumps(shop_res, ensure_ascii=False))
            self.assertEqual(current_identity["values"], {
                "author_name": "Alice",
                "star_code": "[REDACTED]",
                "author_uid": "123456789",
            })
            self.assertEqual(current_identity["configuredSecrets"], {"star_code": True})

            current_visit = visit_res["current"]["StarVisit_Code"]
            self.assertNotIn("AB12CD34", json.dumps(visit_res, ensure_ascii=False))
            self.assertEqual(current_visit["values"], {"star_code": "[REDACTED]"})
            self.assertEqual(current_visit["configuredSecrets"], {"star_code": True})

    def test_get_task_options_reports_unconfigured_password_field_without_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "mxu-Obsyc.json"
            cfg_data = {
                "settings": {"setupVersion": "0.2.6"},
                "instances": [{
                    "id": "default",
                    "name": "默认配置",
                    "tasks": [{
                        "id": "t1",
                        "taskName": "shop_item_scan",
                        "enabled": True,
                        "optionValues": {
                            "ShopItemScan_PublishIdentity": {
                                "type": "input",
                                "values": {"author_name": "Alice", "star_code": "", "author_uid": ""},
                            },
                        },
                    }],
                }],
            }
            cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

            with mock.patch.object(shared, "CONFIG", cfg_path):
                res = mcp_server.get_task_options({"task": "shop_item_scan", "page": "默认配置"})

            current = res["current"]["ShopItemScan_PublishIdentity"]
            self.assertEqual(current["values"]["star_code"], "")
            self.assertEqual(current["configuredSecrets"], {"star_code": False})

    def test_set_task_option_rejects_password_writes_and_preserves_encrypted_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_data = {
                "settings": {"setupVersion": "0.2.6"},
                "instances": [{
                    "id": "default",
                    "name": "默认配置",
                    "tasks": [
                        {
                            "id": "t1",
                            "taskName": "shop_item_scan",
                            "enabled": True,
                            "optionValues": {
                                "ShopItemScan_PublishIdentity": {
                                    "type": "input",
                                    "values": {
                                        "author_name": "OldName",
                                        "star_code": "",
                                        "author_uid": "111111111",
                                    },
                                    "encryptedValues": {
                                        "star_code": "enc:v2:preserved_star_code",
                                    },
                                },
                            },
                        },
                        {
                            "id": "t2",
                            "taskName": "star_visit",
                            "enabled": True,
                            "optionValues": {
                                "StarVisit_Code": {
                                    "type": "input",
                                    "values": {"star_code": ""},
                                    "encryptedValues": {"star_code": "enc:v2:visit_secret"},
                                },
                            },
                        },
                    ],
                }],
            }
            cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                original_bytes = cfg_path.read_bytes()

                # Reject direct write or clear on password fields.
                for payload in (
                    {"star_code": "AB12CD34"},
                    {"author_name": "NewName", "star_code": ""},
                    {"author_name": "NewName", "star_code": "[REDACTED]"},
                ):
                    with self.assertRaisesRegex(mcp_server.ToolError, "加密敏感字段"):
                        mcp_server.set_task_option({
                            "page": "默认配置",
                            "task": "shop_item_scan",
                            "option": "ShopItemScan_PublishIdentity",
                            "value": payload,
                        })

                # Reject empty dict on password-only option.
                with self.assertRaisesRegex(mcp_server.ToolError, "加密敏感字段"):
                    mcp_server.set_task_option({
                        "page": "默认配置",
                        "task": "star_visit",
                        "option": "StarVisit_Code",
                        "value": {},
                    })

                self.assertEqual(cfg_path.read_bytes(), original_bytes)
                self.assertFalse(backups.exists())

                # Updating sibling non-password fields preserves encryptedValues on disk and redacts response.
                reply = mcp_server.set_task_option({
                    "page": "默认配置",
                    "task": "shop_item_scan",
                    "option": "ShopItemScan_PublishIdentity",
                    "value": {"author_name": "NewName", "author_uid": "987654321"},
                })

            self.assertNotIn("encryptedValues", reply["stored"])
            self.assertNotIn("enc:v2:", json.dumps(reply, ensure_ascii=False))
            self.assertEqual(reply["stored"], {
                "type": "input",
                "values": {
                    "author_name": "NewName",
                    "star_code": "[REDACTED]",
                    "author_uid": "987654321",
                },
                "configuredSecrets": {"star_code": True},
            })

            saved_on_disk = mcp_server.read_json(cfg_path)
            saved_identity = saved_on_disk["instances"][0]["tasks"][0]["optionValues"]["ShopItemScan_PublishIdentity"]
            self.assertEqual(saved_identity, {
                "type": "input",
                "values": {
                    "author_name": "NewName",
                    "star_code": "",
                    "author_uid": "987654321",
                },
                "encryptedValues": {
                    "star_code": "enc:v2:preserved_star_code",
                },
            })

    def test_save_config_only_backs_up_sealed_notification_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "mxu-Obsyc.json"
            backups = root / "ai-backups"
            channel = {"type": "serverChanMax", "id": "max"}
            previous = {"settings": {"externalNotification": {"configs": [channel]}}}
            with mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg, BACKUPS=backups):
                for key in ("scx-475415-AbCdEfGhIjKlMnOpQrStUvWx", "enc:v1:legacy"):
                    channel["sendKey"] = key
                    cfg.write_text(json.dumps(previous), encoding="utf-8")
                    with self.assertRaises(mcp_server.ToolError):
                        mcp_server.save_config({})
                    self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")), previous)
                    self.assertEqual(list(backups.iterdir()), [])

                channel["sendKey"] = "enc:v2:sealed"
                telegram = {"type": "telegram", "id": "tg"}
                previous["settings"]["externalNotification"]["configs"].append(telegram)
                for field in ("botToken", "chatId", "messageThreadId"):
                    telegram[field] = "telegram-private"
                    cfg.write_text(json.dumps(previous), encoding="utf-8")
                    with self.assertRaises(mcp_server.ToolError):
                        mcp_server.save_config({})
                    self.assertEqual(list(backups.iterdir()), [])
                    telegram[field] = "enc:v2:sealed"
                bark = {"type": "bark", "id": "bk"}
                previous["settings"]["externalNotification"]["configs"].append(bark)
                bark["deviceKey"] = "SyntheticBarkDeviceKey22"
                cfg.write_text(json.dumps(previous), encoding="utf-8")
                with self.assertRaises(mcp_server.ToolError):
                    mcp_server.save_config({})
                self.assertEqual(list(backups.iterdir()), [])
                bark["deviceKey"] = "enc:v2:sealed"
                cfg.write_text(json.dumps(previous), encoding="utf-8")
                mcp_server.save_config({})
                backup, = backups.glob("*.json")
                self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), previous)

    def test_save_config_succeeds_when_data_dir_is_outside_root(self):
        with tempfile.TemporaryDirectory() as root_tmp, tempfile.TemporaryDirectory() as data_tmp:
            fake_root = Path(root_tmp)
            fake_data_dir = Path(data_tmp)
            cfg_path = fake_data_dir / "config" / "mxu-Obsyc.json"
            backups = fake_data_dir / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_data = {
                "settings": {"setupVersion": "0.2.6"},
                "instances": [{
                    "id": "default",
                    "name": "默认配置",
                    "tasks": [{"id": "1", "taskName": "claim_mail", "enabled": False, "optionValues": {}}],
                }],
            }
            cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

            with mock.patch.multiple(
                shared,
                ROOT=fake_root,
                DATA_DIR=fake_data_dir,
                CONFIG=cfg_path,
                BACKUPS=backups,
            ):
                backup_rel = mcp_server.save_config(cfg_data)
                self.assertTrue((fake_data_dir / backup_rel).is_file())
                self.assertEqual(Path(backup_rel).parts[:2], ("config", "ai-backups"))

            # Also verify fallback to full path when BACKUPS is outside both ROOT and DATA_DIR.
            with tempfile.TemporaryDirectory() as external_tmp:
                external_backups = Path(external_tmp) / "custom-backups"
                with mock.patch.multiple(
                    shared,
                    ROOT=fake_root,
                    DATA_DIR=fake_data_dir,
                    CONFIG=cfg_path,
                    BACKUPS=external_backups,
                ):
                    backup_full = mcp_server.save_config(cfg_data)
                    self.assertTrue(Path(backup_full).is_file())
                    self.assertEqual(Path(backup_full).parent, external_backups)

    def test_handle_set_task_enabled_with_external_data_dir_returns_no_error(self):
        with tempfile.TemporaryDirectory() as data_tmp:
            fake_data_dir = Path(data_tmp)
            cfg_path = fake_data_dir / "config" / "mxu-Obsyc.json"
            backups = fake_data_dir / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_data = {
                "settings": {"setupVersion": "0.2.6"},
                "instances": [{
                    "id": "default",
                    "name": "默认配置",
                    "tasks": [{"id": "1", "taskName": "claim_mail", "enabled": False, "optionValues": {}}],
                }],
            }
            cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=fake_data_dir, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                res = mcp_server.handle({
                    "method": "tools/call",
                    "params": {
                        "name": "set_task_enabled",
                        "arguments": {"page": "默认配置", "task": "claim_mail", "enabled": True},
                    },
                })

            self.assertFalse(res["isError"], res)
            payload = json.loads(res["content"][0]["text"])
            self.assertTrue(payload["enabled"])
            self.assertTrue((fake_data_dir / payload["backup"]).is_file())
            self.assertTrue(mcp_server.read_json(cfg_path)["instances"][0]["tasks"][0]["enabled"])


if __name__ == "__main__":
    unittest.main()
