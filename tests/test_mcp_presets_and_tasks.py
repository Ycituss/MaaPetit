from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from obsyc import mcp as mcp_server
from obsyc.mcp import config_store, shared, task_schema


def _base_config(tasks: list[dict] | None = None) -> dict:
    return {
        "version": "1.0",
        "settings": {
            "setupVersion": "0.3.0-beta.2",
            "theme": "dark",
        },
        "globalOptionValues": {
            "GameKey_Skip": {"type": "select", "caseName": "space"},
        },
        "instances": [
            {
                "id": "inst-default",
                "name": "默认配置",
                "controllerId": "ctrl-1",
                "controllerName": "petit_windows",
                "resourceName": "default",
                "savedDevice": {"name": "desktop"},
                "schedulePolicies": [{"id": "sched-1", "enabled": False}],
                "preActions": [{"type": "wait", "ms": 500}],
                "tasks": copy.deepcopy(tasks) if tasks is not None else [],
            }
        ],
    }


class McpScheobsycndDispatchTests(unittest.TestCase):
    def test_setup_status_ids_distinguish_pages_with_the_same_name(self):
        config = _base_config()
        config["instances"] = [
            {"id": key, "name": name, "tasks": [
                {"id": f"{key}-mail", "taskName": "claim_mail", "enabled": True, "optionValues": {}},
            ]}
            for key, name in (("a", "日常"), ("b", "日常"), ("c", "a"))
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
            shared, CONFIG=Path(tmp) / "config.json", BACKUPS=Path(tmp) / "backups",
            ALLOW_WRITE=True,
        ), mock.patch.object(config_store, "running", return_value=False):
            shared.CONFIG.write_text(json.dumps(config), encoding="utf-8")
            pages = mcp_server.get_setup_status({})["pages"]
            self.assertEqual([page["id"] for page in pages], ["a", "b", "c"])
            for ambiguous in ("日常", "a"):  # duplicate name, then one page's ID and another's name
                with self.subTest(page=ambiguous), self.assertRaisesRegex(mcp_server.ToolError, "get_setup_status"):
                    mcp_server.set_task_enabled({"page": ambiguous, "task": "claim_mail", "enabled": False})
            self.assertEqual(mcp_server.load_config(), config)
            self.assertFalse(shared.BACKUPS.exists())

            mcp_server.set_task_enabled({"page": pages[1]["id"], "task": "claim_mail", "enabled": False})
            config["instances"][1]["tasks"][0]["enabled"] = False
            self.assertEqual(mcp_server.load_config(), config)

    def test_tools_list_exposes_expected_read_and_write_tools_with_strict_schemas(self):
        with mock.patch.object(shared, "ALLOW_WRITE", False):
            ro_tools = mcp_server.handle({"method": "tools/list"})["tools"]
        ro_names = [tool["name"] for tool in ro_tools]
        self.assertEqual(
            ro_names,
            ["get_setup_status", "list_tasks", "list_presets", "get_task_options", "read_manual"],
        )

        with mock.patch.object(shared, "ALLOW_WRITE", True):
            rw_tools = mcp_server.handle({"method": "tools/list"})["tools"]
        rw_by_name = {tool["name"]: tool for tool in rw_tools}
        self.assertEqual(
            list(rw_by_name.keys()),
            [
                "get_setup_status",
                "list_tasks",
                "list_presets",
                "get_task_options",
                "read_manual",
                "set_task_enabled",
                "add_task",
                "remove_task",
                "reorder_tasks",
                "apply_preset",
                "set_task_option",
                "set_game_keys",
            ],
        )
        for tool in rw_tools:
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            self.assertFalse(schema["additionalProperties"])

        self.assertEqual(rw_by_name["list_presets"]["inputSchema"]["required"], [])
        self.assertEqual(rw_by_name["apply_preset"]["inputSchema"]["required"], ["page", "preset"])
        self.assertEqual(rw_by_name["apply_preset"]["inputSchema"]["properties"]["mode"]["enum"], ["replace", "append"])
        for name in ("get_task_options", "set_task_enabled", "set_task_option", "remove_task"):
            properties = rw_by_name[name]["inputSchema"]["properties"]
            self.assertEqual(properties["task_id"]["type"], "string")
            self.assertEqual(properties["index"]["type"], "integer")
            self.assertEqual(properties["index"]["minimum"], 0)
        self.assertEqual(rw_by_name["remove_task"]["inputSchema"]["required"], ["page"])
        self.assertEqual(rw_by_name["reorder_tasks"]["inputSchema"]["required"], ["page"])
        for name in ("set_task_option", "set_game_keys"):
            schema = rw_by_name[name]["inputSchema"]
            self.assertNotIn("merge", schema["required"])
            self.assertEqual(schema["properties"]["merge"]["type"], "boolean")
            self.assertIs(schema["properties"]["merge"]["default"], False)

    def test_read_only_mode_blocks_new_write_tools(self):
        with mock.patch.object(shared, "ALLOW_WRITE", False):
            for name, args in (
                ("apply_preset", {"page": "默认配置", "preset": "DailyClaims"}),
                ("remove_task", {"page": "默认配置", "index": 0}),
                ("reorder_tasks", {"page": "默认配置", "order": [0]}),
            ):
                with self.subTest(tool=name):
                    res = mcp_server.handle({
                        "method": "tools/call",
                        "params": {"name": name, "arguments": args},
                    })
                    self.assertTrue(res["isError"])
                    self.assertIn(name, res["content"][0]["text"])

    def test_handle_validates_argument_types_before_writable_config(self):
        bad_calls = (
            ("apply_preset", {"page": "默认配置", "preset": 123}, "preset"),
            ("apply_preset", {"page": "默认配置", "preset": "DailyClaims", "mode": ["replace"]}, "mode"),
            ("set_task_enabled", {"page": "默认配置", "task": "claim_mail", "index": False, "enabled": True}, "index"),
            ("set_task_option", {"page": "默认配置", "task": "start_game", "task_id": 42}, "task_id"),
            ("set_task_option", {"merge": "true"}, "merge"),
            ("set_game_keys", {"merge": 1}, "merge"),
            ("remove_task", {"page": "默认配置", "index": True}, "index"),
            ("remove_task", {"page": "默认配置", "index": "0"}, "index"),
            ("remove_task", {"page": "默认配置", "task_id": 42}, "task_id"),
            ("reorder_tasks", {"page": "默认配置", "order": "0,1"}, "order"),
            ("reorder_tasks", {"page": "默认配置", "from_index": False, "to_index": 1}, "from_index"),
            ("reorder_tasks", {"page": "默认配置", "from_index": 0, "to_index": "1"}, "to_index"),
        )
        with (
            mock.patch.object(shared, "ALLOW_WRITE", True),
            mock.patch.object(config_store, "writable_config") as writable,
        ):
            for name, arguments, expected_key in bad_calls:
                with self.subTest(name=name, arguments=arguments):
                    res = mcp_server.handle({
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments},
                    })
                    self.assertTrue(res["isError"], res)
                    self.assertIn(expected_key, res["content"][0]["text"])
            writable.assert_not_called()


class McpTaskEnabledTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "config" / "mxu-Obsyc.json"
        self.path.parent.mkdir()
        (root / "interface.json").write_text(json.dumps({
            "controller": [{"name": "first"}, {"name": "second"}],
            "task": [{"name": "claim_mail"}],
            "preset": [{"name": "mail", "task": [{"name": "claim_mail"}]}],
        }), encoding="utf-8")
        self.enterContext(mock.patch.multiple(
            shared, ROOT=root, DATA_DIR=root, CONFIG=self.path, BACKUPS=self.path.parent / "ai-backups",
            ALLOW_WRITE=True,
        ))
        self.enterContext(mock.patch.object(config_store, "running", return_value=False))

    def check_toggle(self, controller, enabled, before, after):
        config = _base_config([
            {"id": "mail", "taskName": "claim_mail", **before},
            {"id": "other", "taskName": "claim_events", "enabled": True, "enabledByController": {"first": True}},
        ])
        page = config["instances"][0]
        if controller is None:
            del page["controllerName"]
        else:
            page["controllerName"] = controller
        self.path.write_text(json.dumps(config), encoding="utf-8")

        result = mcp_server.set_task_enabled({"page": "默认配置", "task": "claim_mail", "enabled": enabled})
        self.assertIs(result["enabled"], enabled)
        self.assertEqual(mcp_server.read_json(shared.ROOT / result["backup"]), config)
        page["tasks"][0] = {"id": "mail", "taskName": "claim_mail", **after}
        self.assertEqual(mcp_server.read_json(self.path), config)

    def test_status_reports_controller_selection_per_page_without_saving(self):
        config = _base_config()
        config["instances"] = []
        tasks = [
            {"taskName": "claim_mail", "enabled": False, "enabledByController": {"first": True, "second": False}},
            {"taskName": "claim_mail", "enabled": True, "enabledByController": {"second": False}},
            {"taskName": "claim_mail", "enabled": True, "enabledByController": {"first": "false", "second": 0}},
            {"taskName": "claim_mail", "enabled": False, "enabledByController": ["first"]},
            {"taskName": "claim_mail", "enabled": True},
        ]
        for controller in ("second", "", None):
            page = {"name": str(controller), "tasks": tasks}
            if controller is not None:
                page["controllerName"] = controller
            config["instances"].append(page)
        self.path.write_text(json.dumps(config), encoding="utf-8")
        before = self.path.read_bytes()
        pages = mcp_server.get_setup_status({})["pages"]
        self.assertEqual([[task["enabled"] for task in page["tasks"]] for page in pages], [
            [False, False, True, False, True],
            [True, True, True, False, True],
            [True, True, True, False, True],
        ])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(shared.BACKUPS.exists())

    def test_queue_summaries_use_the_selected_controller_without_changing_saved_flags(self):
        tasks = [
            {"id": "a", "taskName": "claim_mail", "enabled": True, "enabledByController": {"second": False}},
            {"id": "b", "taskName": "claim_mail", "enabled": False, "enabledByController": {"second": True}},
        ]
        config = _base_config(tasks)
        config["instances"][0]["controllerName"] = "second"
        self.path.write_text(json.dumps(config), encoding="utf-8")
        reordered = mcp_server.reorder_tasks({"page": "默认配置", "order": ["b", "a"]})
        appended = mcp_server.apply_preset({"page": "默认配置", "preset": "mail", "mode": "append"})
        for reply in (reordered, appended):
            self.assertEqual([(t["id"], t["enabled"]) for t in reply["tasks"]], [("b", True), ("a", False)])
        removed = mcp_server.remove_task({"page": "默认配置", "task_id": "b"})
        self.assertTrue(removed["removed"]["enabled"])
        self.assertFalse(removed["tasks"][0]["enabled"])
        self.assertEqual(mcp_server.read_json(self.path)["instances"][0]["tasks"], tasks[:1])

    def test_updates_only_current_controller_when_enabling_or_disabling(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.check_toggle(
                    "second", enabled,
                    {"enabled": not enabled, "enabledByController": {"first": not enabled, "second": not enabled}},
                    {"enabled": enabled, "enabledByController": {"first": not enabled, "second": enabled}},
                )

    def test_missing_or_empty_name_uses_first_controller_even_if_enabled_already_matches(self):
        for name in (None, ""):
            with self.subTest(name=name):
                self.check_toggle(
                    name, False,
                    {"enabled": False, "enabledByController": {"first": True, "second": True}},
                    {"enabled": False, "enabledByController": {"first": False, "second": True}},
                )

    def test_keeps_legacy_tasks_without_a_current_controller_override(self):
        for extras in ({}, {"enabledByController": {}}, {"enabledByController": {"first": True}}):
            with self.subTest(extras=extras):
                self.check_toggle("second", False, {"enabled": True, **extras}, {"enabled": False, **extras})


class McpListPresetsTests(unittest.TestCase):
    def test_list_presets_returns_real_presets_with_localized_metadata(self):
        presets = mcp_server.list_presets({})
        by_name = {item["name"]: item for item in presets}
        for expected in (
            "DailyClaims",
            "CoastalFishing",
            "AutoCook",
            "TreeChopping",
            "BazaarBridgeFishing",
            "InlandLakeFishing",
        ):
            self.assertIn(expected, by_name)

        daily = by_name["DailyClaims"]
        self.assertTrue(daily["label"])
        self.assertNotIn("$preset.", daily["label"])
        self.assertTrue(daily["description"])
        self.assertEqual(
            [(task["task"], task["enabled"]) for task in daily["tasks"]],
            [
                ("claim_mail", True),
                ("claim_events", True),
                ("claim_footprints", True),
                ("claim_encyclopedia", True),
                ("close_game", False),
            ],
        )

    def test_list_presets_filters_developer_tasks_and_redacts_password_fields(self):
        real_interface = mcp_server.load_interface()
        synthetic = copy.deepcopy(real_interface)
        synthetic["presets"] = [
            {
                "name": "OnlyDevPreset",
                "label": "Dev Only",
                "description": "Hidden",
                "task": [{"name": "daily_routine", "enabled": True}],
            },
            {
                "name": "MixedPreset",
                "label": "混合预设",
                "description": "测试脱敏与过滤",
                "task": [
                    {"name": "__MXU_PRETASK__start_game", "enabled": True},
                    {"name": "daily_routine", "enabled": True},
                    {
                        "name": "shop_item_scan",
                        "enabled": True,
                        "option": {
                            "ShopItemScan_PublishIdentity": {
                                "author_name": "Tester",
                                "star_code": "TOPSECRET99",
                                "author_uid": "123456",
                            },
                        },
                    },
                    {
                        "name": "star_visit",
                        "enabled": False,
                        "option": {
                            "StarVisit_Code": {
                                "type": "input",
                                "values": {"star_code": ""},
                                "encryptedValues": {"star_code": "enc:v2:should_not_leak"},
                            },
                        },
                    },
                ],
            },
        ]

        with mock.patch.object(task_schema, "load_interface", return_value=synthetic):
            presets = mcp_server.list_presets({})

        self.assertEqual([p["name"] for p in presets], ["MixedPreset"])
        serialized = json.dumps(presets, ensure_ascii=False)
        self.assertNotIn("TOPSECRET99", serialized)
        self.assertNotIn("enc:v2:", serialized)
        self.assertNotIn("encryptedValues", serialized)
        self.assertNotIn("daily_routine", serialized)

        tasks = presets[0]["tasks"]
        self.assertEqual([t["task"] for t in tasks], ["start_game", "shop_item_scan", "star_visit"])
        self.assertEqual(
            tasks[1]["options"]["ShopItemScan_PublishIdentity"],
            {
                "author_name": "Tester",
                "star_code": "[REDACTED]",
                "author_uid": "123456",
            },
        )
        self.assertEqual(
            tasks[2]["options"]["StarVisit_Code"]["values"],
            {"star_code": "[REDACTED]"},
        )
        self.assertEqual(
            tasks[2]["options"]["StarVisit_Code"]["configuredSecrets"],
            {"star_code": True},
        )


class McpApplyPresetTests(unittest.TestCase):
    def test_apply_preset_replace_writes_desktop_compatible_tasks_and_preserves_page_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "old1", "taskName": "fishing_coastal", "enabled": True, "optionValues": {}, "expanded": False},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                res = mcp_server.handle({
                    "method": "tools/call",
                    "params": {
                        "name": "apply_preset",
                        "arguments": {"page": "默认配置", "preset": "DailyClaims", "mode": None},
                    },
                })

            self.assertFalse(res["isError"], res)
            payload = json.loads(res["content"][0]["text"])
            self.assertEqual(payload["preset"], "DailyClaims")
            self.assertEqual(payload["mode"], "replace")
            self.assertEqual(
                payload["added"],
                ["claim_mail", "claim_events", "claim_footprints", "claim_encyclopedia", "close_game"],
            )
            self.assertEqual(payload["skipped"], [])
            self.assertTrue((root / payload["backup"]).is_file())

            # Backup contains original task queue before replacement.
            backup_cfg = mcp_server.read_json(root / payload["backup"])
            self.assertEqual(backup_cfg["instances"][0]["tasks"][0]["taskName"], "fishing_coastal")

            # Disk config matches desktop SavedTask shape and preserves non-task instance & root fields.
            saved = mcp_server.read_json(cfg_path)
            self.assertEqual(saved["settings"], initial["settings"])
            self.assertEqual(saved["globalOptionValues"], initial["globalOptionValues"])
            inst = saved["instances"][0]
            self.assertEqual(inst["controllerId"], "ctrl-1")
            self.assertEqual(inst["savedDevice"], {"name": "desktop"})
            self.assertEqual(inst["schedulePolicies"], [{"id": "sched-1", "enabled": False}])
            self.assertEqual(inst["preActions"], [{"type": "wait", "ms": 500}])

            tasks = inst["tasks"]
            self.assertEqual(
                [(t["taskName"], t["enabled"]) for t in tasks],
                [
                    ("claim_mail", True),
                    ("claim_events", True),
                    ("claim_footprints", True),
                    ("claim_encyclopedia", True),
                    ("close_game", False),
                ],
            )
            ids = [t["id"] for t in tasks]
            self.assertEqual(len(set(ids)), len(tasks))
            for task in tasks:
                self.assertIsInstance(task["id"], str)
                self.assertEqual(len(task["id"]), 7)
                self.assertIs(task["expanded"], False)
                self.assertIsInstance(task["optionValues"], dict)
            # claim_mail has default options initialized just like desktop applyPreset.
            self.assertEqual(
                tasks[0]["optionValues"]["Mail_DeleteRead"],
                {"type": "select", "caseName": "keep"},
            )

    def test_apply_preset_append_preserves_existing_tasks_secrets_and_skips_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {
                    "id": "keep1",
                    "taskName": "claim_mail",
                    "enabled": False,
                    "optionValues": {
                        "Mail_DeleteRead": {"type": "select", "caseName": "delete"},
                    },
                    "expanded": True,
                },
                {
                    "id": "keep2",
                    "taskName": "star_visit",
                    "enabled": True,
                    "optionValues": {
                        "StarVisit_Code": {
                            "type": "input",
                            "values": {"star_code": ""},
                            "encryptedValues": {"star_code": "enc:v2:secret_visit"},
                        },
                    },
                    "expanded": False,
                },
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                reply = mcp_server.apply_preset({
                    "page": "默认配置",
                    "preset": "DailyClaims",
                    "mode": "append",
                })

            self.assertEqual(reply["mode"], "append")
            self.assertEqual(reply["skipped"], ["claim_mail"])
            self.assertEqual(
                reply["added"],
                ["claim_events", "claim_footprints", "claim_encyclopedia", "close_game"],
            )
            self.assertNotIn("enc:v2:", json.dumps(reply, ensure_ascii=False))

            saved_tasks = mcp_server.read_json(cfg_path)["instances"][0]["tasks"]
            self.assertEqual(
                [t["taskName"] for t in saved_tasks],
                [
                    "claim_mail",
                    "star_visit",
                    "claim_events",
                    "claim_footprints",
                    "claim_encyclopedia",
                    "close_game",
                ],
            )
            # Existing tasks stayed completely intact.
            self.assertEqual(saved_tasks[0]["id"], "keep1")
            self.assertIs(saved_tasks[0]["enabled"], False)
            self.assertEqual(saved_tasks[0]["optionValues"]["Mail_DeleteRead"], {"type": "select", "caseName": "delete"})
            self.assertEqual(
                saved_tasks[1]["optionValues"]["StarVisit_Code"]["encryptedValues"],
                {"star_code": "enc:v2:secret_visit"},
            )

    def test_apply_preset_replace_preserves_encrypted_values_and_ignores_preset_passwords(self):
        real_interface = mcp_server.load_interface()
        synthetic = copy.deepcopy(real_interface)
        synthetic["presets"] = [
            {
                "name": "ShopScanPreset",
                "label": "商店扫描预设",
                "description": "含普通选项与密码字段覆盖",
                "task": [
                    {
                        "name": "shop_item_scan",
                        "enabled": True,
                        "option": {
                            "ShopItemScan_PublishIdentity": {
                                "author_name": "PresetAuthor",
                                "star_code": "SHOULD_NOT_BE_WRITTEN",
                                "author_uid": "555666777",
                            },
                        },
                    },
                    {
                        "name": "claim_mail",
                        "enabled": True,
                        "option": {
                            "Mail_DeleteRead": "delete",
                        },
                    },
                    {
                        "name": "redeem_codes",
                        "enabled": True,
                        "option": {
                            "Redeem_UseBuiltin": "No",
                        },
                    },
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {
                    "id": "shop1",
                    "taskName": "shop_item_scan",
                    "enabled": True,
                    "optionValues": {
                        "ShopItemScan_PublishIdentity": {
                            "type": "input",
                            "values": {"author_name": "Old", "star_code": "", "author_uid": "111"},
                            "encryptedValues": {"star_code": "enc:v2:existing_star_secret"},
                        },
                    },
                    "expanded": False,
                },
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
                mock.patch.object(task_schema, "load_interface", return_value=synthetic),
            ):
                reply = mcp_server.apply_preset({
                    "page": "默认配置",
                    "preset": "ShopScanPreset",
                    "mode": "replace",
                })

            reply_text = json.dumps(reply, ensure_ascii=False)
            self.assertNotIn("enc:v2:", reply_text)
            self.assertNotIn("SHOULD_NOT_BE_WRITTEN", reply_text)

            saved_tasks = mcp_server.read_json(cfg_path)["instances"][0]["tasks"]
            saved_identity = saved_tasks[0]["optionValues"]["ShopItemScan_PublishIdentity"]
            self.assertEqual(
                saved_identity,
                {
                    "type": "input",
                    "values": {
                        "author_name": "PresetAuthor",
                        "star_code": "",
                        "author_uid": "555666777",
                    },
                    "encryptedValues": {
                        "star_code": "enc:v2:existing_star_secret",
                    },
                },
            )
            self.assertEqual(
                saved_tasks[1]["optionValues"]["Mail_DeleteRead"],
                {"type": "select", "caseName": "delete"},
            )
            self.assertEqual(
                saved_tasks[2]["optionValues"]["Redeem_UseBuiltin"],
                {"type": "switch", "value": False},
            )

    def test_apply_preset_replace_prefers_encrypted_values_over_legacy_plaintext_across_duplicate_tasks(self):
        real_interface = mcp_server.load_interface()
        synthetic = copy.deepcopy(real_interface)
        synthetic["presets"] = [
            {
                "name": "ShopScanOnly",
                "label": "商店扫描",
                "description": "多条同名任务密文与旧明文混合回归测试",
                "task": [
                    {
                        "name": "shop_item_scan",
                        "enabled": True,
                        "option": {
                            "ShopItemScan_PublishIdentity": {
                                "author_name": "PresetAuthor",
                                "author_uid": "555666777",
                            },
                        },
                    },
                ],
            }
        ]

        enc_task = {
            "id": "shop1",
            "taskName": "shop_item_scan",
            "enabled": True,
            "optionValues": {
                "ShopItemScan_PublishIdentity": {
                    "type": "input",
                    "values": {"author_name": "Old1", "star_code": "", "author_uid": "111"},
                    "encryptedValues": {"star_code": "enc:v2:sealed_secret"},
                },
            },
            "expanded": False,
        }
        legacy_plain_task = {
            "id": "shop2",
            "taskName": "shop_item_scan",
            "enabled": True,
            "optionValues": {
                "ShopItemScan_PublishIdentity": {
                    "type": "input",
                    "values": {"author_name": "Old2", "star_code": "LEGACY_PLAIN_CODE", "author_uid": "222"},
                },
            },
            "expanded": False,
        }

        for order_name, pair in (
            ("encrypted_first", [enc_task, legacy_plain_task]),
            ("plaintext_first", [legacy_plain_task, enc_task]),
        ):
            with self.subTest(order=order_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg_path = root / "config" / "mxu-Obsyc.json"
                backups = root / "config" / "ai-backups"
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                cfg_path.write_text(json.dumps(_base_config(pair), ensure_ascii=False), encoding="utf-8")

                with (
                    mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                    mock.patch.object(config_store, "running", return_value=False),
                    mock.patch.object(task_schema, "load_interface", return_value=synthetic),
                ):
                    # The proposed replacement still prefers the sealed value in either
                    # order. The old file cannot be backed up safely, so the write must stop.
                    before = cfg_path.read_bytes()
                    with mock.patch.object(config_store, "save_config", wraps=config_store.save_config) as save:
                        with self.assertRaisesRegex(mcp_server.ToolError, "桌面端") as error:
                            mcp_server.apply_preset({
                                "page": "默认配置",
                                "preset": "ShopScanOnly",
                                "mode": "replace",
                            })
                    self.assertNotIn("LEGACY_PLAIN_CODE", str(error.exception))
                    self.assertNotIn("enc:v2:", str(error.exception))
                    self.assertEqual(cfg_path.read_bytes(), before)
                    self.assertFalse(list(backups.glob("*.json")))
                    proposed = save.call_args.args[0]
                saved_identity = proposed["instances"][0]["tasks"][0]["optionValues"][
                    "ShopItemScan_PublishIdentity"
                ]
                self.assertEqual(
                    saved_identity,
                    {
                        "type": "input",
                        "values": {
                            "author_name": "PresetAuthor",
                            "star_code": "",
                            "author_uid": "555666777",
                        },
                        "encryptedValues": {
                            "star_code": "enc:v2:sealed_secret",
                        },
                    },
                )

    def test_apply_preset_rejects_unknown_preset_page_and_mode_without_modifying_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(_base_config(), ensure_ascii=False), encoding="utf-8")
            original_bytes = cfg_path.read_bytes()

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                with self.assertRaisesRegex(mcp_server.ToolError, "没有预设"):
                    mcp_server.apply_preset({"page": "默认配置", "preset": "NonExistentPreset"})
                with self.assertRaisesRegex(mcp_server.ToolError, "找不到配置页"):
                    mcp_server.apply_preset({"page": "不存在的页", "preset": "DailyClaims"})
                with self.assertRaisesRegex(mcp_server.ToolError, "mode"):
                    mcp_server.apply_preset({"page": "默认配置", "preset": "DailyClaims", "mode": "merge"})
                for value in ("append", None):
                    with self.subTest(mod=value):
                        result = mcp_server.handle({
                            "method": "tools/call",
                            "params": {"name": "apply_preset", "arguments": {
                                "page": "默认配置", "preset": "DailyClaims", "mod": value,
                            }},
                        })
                        self.assertTrue(result["isError"], result)
                        self.assertIn("mod", result["content"][0]["text"])

            self.assertEqual(cfg_path.read_bytes(), original_bytes)
            self.assertFalse(backups.exists())


class McpSavedTaskSelectionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "config" / "mxu-Obsyc.json"
        self.path.parent.mkdir()
        self.backups = self.path.parent / "ai-backups"
        self.config = _base_config([
            {"id": "original", "taskName": "start_game", "enabled": True,
             "optionValues": {"StartGameTimeout": {"type": "input", "values": {"seconds": "60"}}}},
            {"id": "hidden", "taskName": "daily_routine", "enabled": True, "optionValues": {}},
            {"id": "copy", "taskName": "__MXU_PRETASK__start_game_macos", "enabled": True,
             "optionValues": {"StartGameTimeout": {"type": "input", "values": {"seconds": "120"}}}},
            {"id": "mail", "taskName": "claim_mail", "enabled": True, "optionValues": {}},
        ])
        self.path.write_text(json.dumps(self.config), encoding="utf-8")
        self.enterContext(mock.patch.multiple(
            shared, DATA_DIR=root, CONFIG=self.path, BACKUPS=self.backups,
            ALLOW_WRITE=True,
        ))
        self.enterContext(mock.patch.object(config_store, "running", return_value=False))

    def call(self, name, **args):
        return mcp_server.handle({
            "method": "tools/call",
            "params": {"name": name, "arguments": {"page": "默认配置", "task": "start_game", **args}},
        })

    def test_duplicate_names_return_visible_choices_without_reading_options_or_writing(self):
        before = self.path.read_bytes()
        for tool, args in (
            ("get_task_options", {}),
            ("set_task_enabled", {"enabled": False}),
            ("set_task_option", {"option": "StartGameTimeout", "value": {"seconds": "180"}}),
        ):
            with self.subTest(tool=tool):
                result = self.call(tool, **args)
                self.assertTrue(result["isError"])
                message = result["content"][0]["text"]
                for item in ("task_id", "index", "original", "copy"):
                    self.assertIn(item, message)
                self.assertNotIn("hidden", message)
                self.assertNotIn("seconds", message)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.backups.exists())

    def test_visible_index_and_id_select_only_the_copy_including_legacy_aliases(self):
        visible = mcp_server.get_setup_status({})["pages"][0]["tasks"]
        self.assertEqual([entry["task"] for entry in visible], ["start_game", "start_game", "claim_mail"])
        read = self.call("get_task_options", index=1)
        self.assertFalse(read["isError"], read)
        current = json.loads(read["content"][0]["text"])["current"]
        self.assertEqual(current["StartGameTimeout"]["values"], {"seconds": "120"})
        toggle = self.call("set_task_enabled", task_id="copy", enabled=False)
        self.assertFalse(toggle["isError"], toggle)
        edit = self.call("set_task_option", task="__MXU_PRETASK__start_game", task_id="copy", index=1,
                         option="StartGameTimeout", value={"seconds": "180"})
        self.assertFalse(edit["isError"], edit)
        expected = self.config["instances"][0]["tasks"][2]
        expected["enabled"] = False
        expected["optionValues"]["StartGameTimeout"]["values"]["seconds"] = "180"
        self.assertEqual(mcp_server.read_json(self.path), self.config)
        self.assertEqual(len(list(self.backups.glob("*.json"))), 2)

    def test_partial_update_preserves_the_other_stop_limit_and_can_clear_one(self):
        key = "CoastalFishing_CustomStopLimits"
        previous = {"target_catches": "30", "max_duration_minutes": "45"}
        self.path.write_text(json.dumps(_base_config([{
            "id": "coast", "taskName": "fishing_coastal", "enabled": True,
            "optionValues": {key: {"type": "input", "values": previous}},
        }])), encoding="utf-8")

        def update(value, **kwargs):
            return self.call("set_task_option", task="fishing_coastal", option=key, value=value, **kwargs)

        def current():
            result = self.call("get_task_options", task="fishing_coastal")
            self.assertFalse(result["isError"], result)
            return json.loads(result["content"][0]["text"])["current"][key]["values"]

        result = update({"target_catches": "50"}, merge=True)
        self.assertFalse(result["isError"], result)
        self.assertEqual(current(), {**previous, "target_catches": "50"})
        self.assertFalse(update({"target_catches": ""}, merge=True)["isError"])
        self.assertEqual(current(), {**previous, "target_catches": ""})

        before = self.path.read_bytes()
        backups = set(self.backups.iterdir())
        for value in ({}, {"max_duration_minutes": ""}, {"target_catches": "0"}, {"unknown": "2"}):
            self.assertTrue(update(value, merge=True)["isError"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(set(self.backups.iterdir()), backups)

        # Existing callers replace the entire group and get defaults for omitted fields.
        self.assertFalse(update({"target_catches": "20"})["isError"])
        self.assertEqual(current(), {"target_catches": "20", "max_duration_minutes": ""})

    def test_merge_rejects_invalid_retained_limit_until_corrected(self):
        key = "CoastalFishing_CustomStopLimits"
        definition = mcp_server.load_interface()["options"][key]
        saved = {"type": "input", "values": {"target_catches": "12", "max_duration_minutes": "0"}}
        with self.assertRaisesRegex(mcp_server.ToolError, "max_duration_minutes"):
            mcp_server.checked_value(key, definition, {"target_catches": ""}, saved, merge=True)
        result = mcp_server.checked_value(key, definition, {"max_duration_minutes": " 10 "}, saved, merge=True)
        self.assertEqual(result["values"], {"target_catches": "12", "max_duration_minutes": "10"})

    def test_game_keys_rejects_ambiguous_or_mistyped_values_before_saving(self):
        before = self.path.read_bytes()
        for args in ({"value": "g", "values": {"key": "tab"}}, {"values": "g"}):
            with self.subTest(args=args):
                result = mcp_server.handle({"method": "tools/call", "params": {
                    "name": "set_game_keys", "arguments": {"option": "GameKey_Map", **args},
                }})
                self.assertTrue(result["isError"], result)
                self.assertIn("values", result["content"][0]["text"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.backups.exists())

    def test_merge_game_keys_keeps_saved_hotkeys_and_fills_missing_defaults(self):
        with self.assertRaisesRegex(mcp_server.ToolError, "merge"):
            mcp_server.set_game_keys({"option": "GameKey_Skip", "value": "space", "merge": True})
        self.assertFalse(self.backups.exists())
        key = "GameKey_Test"
        definition = {"type": "hotkey", "hotkeys": [
            {"name": "first", "default": "a"}, {"name": "second", "default": "b"}, {"name": "third", "default": "c"},
        ]}
        interface = {"global_options": [key], "options": {key: definition}}
        self.config["globalOptionValues"] = {key: {"type": "hotkey", "values": {"first": "x", "obsolete": "z"}}}
        self.path.write_text(json.dumps(self.config), encoding="utf-8")
        with mock.patch.object(task_schema, "load_interface", return_value=interface):
            result = mcp_server.set_game_keys({"option": key, "value": None, "values": {"second": "y"}, "merge": True})
        self.assertEqual(result["stored"]["values"], {"first": "x", "second": "y", "third": "c"})
        self.assertEqual(mcp_server.read_json(self.path)["globalOptionValues"][key], result["stored"])

    def test_duplicate_options_keep_each_tasks_private_fields_separate(self):
        key = "ShopItemScan_PublishIdentity"
        tasks = [
            {"id": name, "taskName": "shop_item_scan", "enabled": True, "optionValues": {key: {
                "type": "input", "values": {"author_name": name, "star_code": "", "author_uid": "123456789"},
                "encryptedValues": {"star_code": f"enc:v2:fixture-{name}"},
            }}}
            for name in ("a", "b")
        ]
        self.path.write_text(json.dumps(_base_config(tasks)), encoding="utf-8")
        query = self.call("get_task_options", task="shop_item_scan", task_id="b")
        self.assertFalse(query["isError"], query)
        current = json.loads(query["content"][0]["text"])["current"][key]
        self.assertEqual(current["values"]["author_name"], "b")
        self.assertEqual(current["values"]["star_code"], "[REDACTED]")
        edit = self.call("set_task_option", task="shop_item_scan", index=1, option=key,
                         value={"author_name": "C"}, merge=True)
        self.assertFalse(edit["isError"], edit)
        blocked = self.call("set_task_option", task="shop_item_scan", index=1, option=key,
                            value={"star_code": ""}, merge=True)
        self.assertTrue(blocked["isError"])
        self.assertEqual(len(list(self.backups.iterdir())), 1)
        self.assertNotIn("enc:v2:", json.dumps([query, edit]))
        saved = mcp_server.read_json(self.path)["instances"][0]["tasks"]
        self.assertEqual(saved[0], tasks[0])
        self.assertEqual(saved[1]["optionValues"][key]["values"]["author_name"], "C")
        self.assertEqual(saved[1]["optionValues"][key]["values"]["author_uid"], "123456789")
        self.assertEqual(
            saved[1]["optionValues"][key]["encryptedValues"],
            tasks[1]["optionValues"][key]["encryptedValues"],
        )

    def test_conflicting_or_invalid_selectors_never_fall_back_to_name(self):
        before = self.path.read_bytes()
        for selector in (
            {"index": 0, "task_id": "copy"}, {"index": 2}, {"task_id": "hidden"},
            {"task_id": " "}, {"index": -1}, {"index": 3}, {"task_id": "copy", "task": "claim_mail"},
        ):
            with self.subTest(selector=selector):
                result = self.call("set_task_enabled", enabled=False, **selector)
                self.assertTrue(result["isError"], result)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.backups.exists())

    def test_lookup_requires_page_for_selectors_but_keeps_unique_and_schema_only_queries(self):
        for selector in ({"task_id": "copy"}, {"index": 0}):
            result = self.call("get_task_options", page=None, **selector)
            self.assertTrue(result["isError"])
            self.assertIn("page", result["content"][0]["text"])
        schema = self.call("get_task_options", page=None, task_id=None, index=None)
        self.assertFalse(schema["isError"])
        self.assertNotIn("current", json.loads(schema["content"][0]["text"]))
        self.assertFalse(self.call("set_task_enabled", task="claim_mail", enabled=False)["isError"])
        self.assertFalse(mcp_server.read_json(self.path)["instances"][0]["tasks"][3]["enabled"])


class McpRemoveTaskTests(unittest.TestCase):
    def test_remove_task_by_name_id_index_and_legacy_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "sg1", "taskName": "__MXU_PRETASK__start_game", "enabled": True, "optionValues": {}},
                {"id": "dev1", "taskName": "daily_routine", "enabled": False, "optionValues": {}},
                {"id": "f1", "taskName": "fishing_coastal", "enabled": True, "optionValues": {}},
                {"id": "f2", "taskName": "fishing_coastal", "enabled": False, "optionValues": {}},
                {"id": "c1", "taskName": "close_game", "enabled": False, "optionValues": {}},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                # Remove legacy start_game by canonical name.
                r1 = mcp_server.remove_task({"page": "默认配置", "task": "start_game"})
                self.assertEqual(r1["removed"], {"index": 0, "id": "sg1", "task": "start_game", "enabled": True})
                self.assertEqual([t["id"] for t in r1["tasks"]], ["f1", "f2", "c1"])
                self.assertTrue((root / r1["backup"]).is_file())

                # Ambiguous duplicate task name is rejected cleanly.
                with self.assertRaisesRegex(mcp_server.ToolError, "多个同名任务"):
                    mcp_server.remove_task({"page": "默认配置", "task": "fishing_coastal"})

                # Disambiguate by task_id.
                r2 = mcp_server.remove_task({"page": "默认配置", "task_id": "f2"})
                self.assertEqual(r2["removed"]["id"], "f2")
                self.assertEqual([t["id"] for t in r2["tasks"]], ["f1", "c1"])

                # Remove by visible index (skips hidden dev1!).
                r3 = mcp_server.remove_task({"page": "默认配置", "index": 1, "task": "close_game"})
                self.assertEqual(r3["removed"]["id"], "c1")
                self.assertEqual([t["id"] for t in r3["tasks"]], ["f1"])

            # Hidden developer task remained untouched on disk.
            remaining_raw = mcp_server.read_json(cfg_path)["instances"][0]["tasks"]
            self.assertEqual([t["id"] for t in remaining_raw], ["dev1", "f1"])

    def test_remove_task_rejects_invalid_locators_bounds_conflicts_and_dev_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "dev1", "taskName": "daily_routine", "enabled": False, "optionValues": {}},
                {"id": "m1", "taskName": "claim_mail", "enabled": True, "optionValues": {}},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")
            original_bytes = cfg_path.read_bytes()

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                for bad_args in (
                    {"page": "默认配置"},
                    {"page": "默认配置", "index": -1},
                    {"page": "默认配置", "index": 1},
                    {"page": "默认配置", "index": True},
                    {"page": "默认配置", "task": "daily_routine"},
                    {"page": "默认配置", "task_id": "dev1"},
                    {"page": "默认配置", "task": "close_game"},
                    {"page": "默认配置", "index": 0, "task": "close_game"},
                ):
                    with self.subTest(bad_args=bad_args):
                        with self.assertRaises(mcp_server.ToolError):
                            mcp_server.remove_task(bad_args)

            self.assertEqual(cfg_path.read_bytes(), original_bytes)
            self.assertFalse(backups.exists())


class McpReorderTasksTests(unittest.TestCase):
    def test_reorder_tasks_supports_index_order_id_order_name_order_and_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "t1", "taskName": "__MXU_PRETASK__start_game", "enabled": True, "optionValues": {}},
                {"id": "dev1", "taskName": "daily_routine", "enabled": False, "optionValues": {}},
                {
                    "id": "t2",
                    "taskName": "star_visit",
                    "enabled": True,
                    "optionValues": {
                        "StarVisit_Code": {
                            "type": "input",
                            "values": {"star_code": ""},
                            "encryptedValues": {"star_code": "enc:v2:keep_me"},
                        },
                    },
                },
                {"id": "t3", "taskName": "close_game", "enabled": False, "optionValues": {}},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                # 1. Reorder by 0-based indices.
                r1 = mcp_server.reorder_tasks({"page": "默认配置", "order": [2, 0, 1]})
                self.assertEqual([t["id"] for t in r1["tasks"]], ["t3", "t1", "t2"])
                self.assertTrue((root / r1["backup"]).is_file())

                # 2. Reorder by task IDs.
                r2 = mcp_server.reorder_tasks({"page": "默认配置", "order": ["t2", "t3", "t1"]})
                self.assertEqual([t["id"] for t in r2["tasks"]], ["t2", "t3", "t1"])

                # 3. Reorder by unique task names (accepting legacy alias).
                r3 = mcp_server.reorder_tasks({
                    "page": "默认配置",
                    "order": ["__MXU_PRETASK__start_game", "close_game", "star_visit"],
                })
                self.assertEqual([t["id"] for t in r3["tasks"]], ["t1", "t3", "t2"])

                # 4. Move single task via from_index -> to_index through JSON-RPC handle().
                res = mcp_server.handle({
                    "method": "tools/call",
                    "params": {
                        "name": "reorder_tasks",
                        "arguments": {"page": "默认配置", "from_index": 2, "to_index": 0},
                    },
                })
                self.assertFalse(res["isError"], res)
                r4 = json.loads(res["content"][0]["text"])
                self.assertEqual([t["id"] for t in r4["tasks"]], ["t2", "t1", "t3"])
                self.assertNotIn("enc:v2:", res["content"][0]["text"])

            # Hidden developer task stayed in its original raw slot (index 1) and encryptedValues survived intact.
            saved_raw = mcp_server.read_json(cfg_path)["instances"][0]["tasks"]
            self.assertEqual([t["id"] for t in saved_raw], ["t2", "dev1", "t1", "t3"])
            self.assertEqual(
                saved_raw[0]["optionValues"]["StarVisit_Code"]["encryptedValues"],
                {"star_code": "enc:v2:keep_me"},
            )

    def test_reorder_tasks_with_duplicate_task_names_allows_ids_and_rejects_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "f1", "taskName": "fishing_coastal", "enabled": True, "optionValues": {}},
                {"id": "f2", "taskName": "fishing_coastal", "enabled": False, "optionValues": {}},
                {"id": "c1", "taskName": "close_game", "enabled": False, "optionValues": {}},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                with self.assertRaisesRegex(mcp_server.ToolError, "重复任务名"):
                    mcp_server.reorder_tasks({
                        "page": "默认配置",
                        "order": ["fishing_coastal", "close_game", "fishing_coastal"],
                    })
                self.assertFalse(backups.exists())

                reply = mcp_server.reorder_tasks({"page": "默认配置", "order": ["f2", "c1", "f1"]})
                self.assertEqual([t["id"] for t in reply["tasks"]], ["f2", "c1", "f1"])

    def test_reorder_tasks_strictly_rejects_duplicates_missing_oob_and_invalid_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            backups = root / "config" / "ai-backups"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            initial = _base_config([
                {"id": "t1", "taskName": "claim_mail", "enabled": True, "optionValues": {}},
                {"id": "t2", "taskName": "claim_events", "enabled": True, "optionValues": {}},
                {"id": "t3", "taskName": "close_game", "enabled": False, "optionValues": {}},
            ])
            cfg_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")
            original_bytes = cfg_path.read_bytes()

            bad_cases = (
                {"page": "默认配置"},
                {"page": "默认配置", "order": [0, 1, 2], "from_index": 0, "to_index": 1},
                {"page": "默认配置", "from_index": 0},
                {"page": "默认配置", "to_index": 1},
                {"page": "默认配置", "from_index": -1, "to_index": 1},
                {"page": "默认配置", "from_index": 0, "to_index": 3},
                {"page": "默认配置", "order": []},
                {"page": "默认配置", "order": [0, 1]},  # missing index 2
                {"page": "默认配置", "order": [0, 0, 1]},  # duplicate index
                {"page": "默认配置", "order": [0, 1, 3]},  # out of bounds
                {"page": "默认配置", "order": [-1, 0, 1]},  # negative index
                {"page": "默认配置", "order": [0, "claim_events", 2]},  # mixed types
                {"page": "默认配置", "order": [True, False, 2]},  # booleans
                {"page": "默认配置", "order": ["t1", "t2"]},  # missing id
                {"page": "默认配置", "order": ["t1", "t1", "t2"]},  # duplicate id
                {"page": "默认配置", "order": ["t1", "t2", "unknown_id"]},  # unknown id
                {"page": "默认配置", "order": ["claim_mail", "close_game"]},  # missing task name
                {"page": "默认配置", "order": ["claim_mail", "claim_mail", "close_game"]},  # duplicate name
                {"page": "默认配置", "order": ["claim_mail", "claim_events", "auto_cook"]},  # unknown task on page
            )

            with (
                mock.patch.multiple(shared, DATA_DIR=root, CONFIG=cfg_path, BACKUPS=backups, ALLOW_WRITE=True),
                mock.patch.object(config_store, "running", return_value=False),
            ):
                for bad_args in bad_cases:
                    with self.subTest(bad_args=bad_args):
                        with self.assertRaises(mcp_server.ToolError):
                            mcp_server.reorder_tasks(bad_args)

            # Never lost a task or touched disk on any invalid request.
            self.assertEqual(cfg_path.read_bytes(), original_bytes)
            self.assertFalse(backups.exists())


if __name__ == "__main__":
    unittest.main()
