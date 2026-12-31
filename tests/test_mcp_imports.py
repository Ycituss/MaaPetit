"""Import and state-sharing contracts for the MCP package."""
import ast
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from obsyc import mcp
from obsyc.mcp import config_store, mutations, queries, server, shared


SUBMODULES = ("shared", "config_store", "manual", "mutations", "queries", "server", "task_schema")


@pytest.mark.parametrize("module", SUBMODULES)
def test_submodule_does_not_import_package(module):
    path = Path(mcp.__path__[0]) / f"{module}.py"
    # Walk function bodies too, since a cold import won't execute deferred imports.
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            reverse = any(alias.name == "obsyc.mcp" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            reverse = (
                (node.level == 1 and node.module is None)
                or node.module == "obsyc.mcp"
                or (node.module == "obsyc" and any(alias.name == "mcp" for alias in node.names))
            )
        else:
            continue
        assert not reverse, f"{path.name}:{node.lineno}: {ast.unparse(node)}"


@pytest.mark.parametrize("module", SUBMODULES)
def test_submodule_imports_without_package_exports(module, tmp_path):
    # An ordinary dotted import runs __init__ first, masking dependencies on its exports.
    # Give the child an empty package that points to the real submodule directory.
    package = tmp_path / "mcp"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import sys\n__path__.append(sys.argv[2])\n", encoding="utf-8",
    )
    script = (
        "import sys, obsyc\n"
        "obsyc.__path__.insert(0, sys.argv[1])\n"
        f"import obsyc.mcp.{module}\n"
        "assert not hasattr(obsyc.mcp, 'ToolError')\n"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(tmp_path), mcp.__path__[0]],
        check=True, timeout=15,
    )


def test_package_keeps_existing_exports():
    public = """
        datetime argparse errno io json os Path re subprocess sys tempfile uuid4 data_directory app_root
        ROOT DATA_DIR CONFIG BACKUPS MANUAL PROTOCOL_VERSION MAX_BACKUPS ALLOW_WRITE
        ToolError InvalidParamsError read_json
        task_schema HIDDEN_GROUPS ROUTE_TEST_ENTRY load_interface visible LEGACY_START_GAME_NAMES
        canonical_task_name task_definitions option_keys describe_option page_of task_of checked_value
        config_store LINUX_APP_NAMES running load_config save_config writable_config
        manual read_manual queries get_setup_status list_tasks list_presets get_task_options
        mutations set_task_enabled add_task remove_task reorder_tasks apply_preset set_task_option set_game_keys
        server PAGE TASK READ_TOOLS WRITE_TOOLS tools schema handle text_result main
    """.split()
    private = """
        _DEFAULT_MANUAL _password_field_names _YES_CASE_NAMES _NO_CASE_NAMES _is_visible_entry
        _visible_task_entries _summarize_page_tasks _find_duplicates _new_task_id _resolve_preset_task_def
        _find_switch_case _default_option_value _initialize_option_values _convert_preset_option_value
        _preserve_task_secrets _redact_preset_option_value _visible_presets _redact_option_value
        _linux_running _macos_running _BACKUP_SECRETS _BACKUP_METADATA _remove_legacy_webhooks
        _prepare_backup _display_backup_path _FENCE_RE _parse_markdown_headings _iter_nav_items
        _slug_from_manual_path _load_structured_manual_pages _match_text _read_legacy_manual
    """.split()
    assert len(set(public)) == 69
    assert set(public + private) <= set(dir(mcp))
    assert not [name for name in public + private if not hasattr(mcp, name)]
    assert mcp.__doc__ == server.__doc__


def test_cli_write_flag_controls_listing_queries_and_mutations(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"instances": [{"name": "A", "tasks": []}]}), encoding="utf-8")
    monkeypatch.setattr(shared, "CONFIG", config)
    monkeypatch.setattr(shared, "BACKUPS", tmp_path / "backups")
    monkeypatch.setattr(shared, "ALLOW_WRITE", False)
    monkeypatch.setattr(config_store, "running", lambda: False)
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    args = {"page": "A", "task": "claim_mail"}
    for enabled in (True, False):
        monkeypatch.setattr(sys, "argv", ["mcp", "--allow-write"] if enabled else ["mcp"])
        server.main()
        assert shared.ALLOW_WRITE is mcp.ALLOW_WRITE is enabled
        assert ("add_task" in server.tools()) is enabled
        status = queries.get_setup_status({})
        assert status["write_enabled"] is status["can_write"] is enabled
        if enabled:
            assert mutations.add_task(args)["task"] == "claim_mail"
        else:
            with pytest.raises(shared.ToolError, match="只读"):
                mutations.add_task(args)
