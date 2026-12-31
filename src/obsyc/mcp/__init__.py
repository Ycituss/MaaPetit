# Keep the original package-level imports available to existing callers.
from datetime import datetime
import argparse
import errno
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from uuid import uuid4

import obsyc.mcp.shared as shared
from .shared import (
    app_root,
    data_directory,
    ROOT,
    DATA_DIR,
    CONFIG,
    BACKUPS,
    MANUAL,
    _DEFAULT_MANUAL,
    PROTOCOL_VERSION,
    MAX_BACKUPS,
    ToolError,
    InvalidParamsError,
    read_json,
)
from .task_schema import (
    HIDDEN_GROUPS,
    ROUTE_TEST_ENTRY,
    load_interface,
    visible,
    LEGACY_START_GAME_NAMES,
    canonical_task_name,
    task_definitions,
    option_keys,
    _password_field_names,
    _YES_CASE_NAMES,
    _NO_CASE_NAMES,
    _is_visible_entry,
    _visible_task_entries,
    _summarize_page_tasks,
    _find_duplicates,
    _new_task_id,
    _resolve_preset_task_def,
    _find_switch_case,
    _default_option_value,
    _initialize_option_values,
    _convert_preset_option_value,
    _preserve_task_secrets,
    _redact_preset_option_value,
    _visible_presets,
    _redact_option_value,
    describe_option,
    page_of,
    task_of,
    checked_value,
)
from .config_store import (
    LINUX_APP_NAMES,
    _linux_running,
    _macos_running,
    running,
    load_config,
    _BACKUP_SECRETS,
    _BACKUP_METADATA,
    _remove_legacy_webhooks,
    _prepare_backup,
    _display_backup_path,
    save_config,
    writable_config,
)
from .manual import (
    _FENCE_RE,
    _parse_markdown_headings,
    _iter_nav_items,
    _slug_from_manual_path,
    _load_structured_manual_pages,
    _match_text,
    _read_legacy_manual,
    read_manual,
)
from .queries import get_setup_status, list_tasks, list_presets, get_task_options
from .mutations import (
    set_task_enabled,
    add_task,
    remove_task,
    reorder_tasks,
    apply_preset,
    set_task_option,
    set_game_keys,
)
from .server import PAGE, TASK, READ_TOOLS, WRITE_TOOLS, tools, schema, handle, text_result, main
from .server import __doc__ as __doc__


def __getattr__(name):
    # The command line can change this flag after the package is imported.
    if name == "ALLOW_WRITE":
        return shared.ALLOW_WRITE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"ALLOW_WRITE"})
