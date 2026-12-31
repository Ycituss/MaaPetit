from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

import obsyc.mcp.shared as shared
import obsyc.mcp.task_schema as task_schema
from .shared import ToolError, read_json


LINUX_APP_NAMES = {"obsyc", "mxu"}
def _linux_running(proc_root=Path("/proc")):
    """Inspect /proc on Linux for Obsyc/mxu processes. Fail-closed on error."""
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return True
    self_pid = str(os.getpid())
    for entry in entries:
        if not entry.name.isdigit() or entry.name == self_pid:
            continue
        identified = False
        exited = False
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip().lower()
            identified = True
            if comm in LINUX_APP_NAMES:
                return True
        except (FileNotFoundError, ProcessLookupError):
            exited = True
        except OSError as err:
            if err.errno in (errno.ENOENT, errno.ESRCH):
                exited = True
        if not exited:
            try:
                raw_cmd = (entry / "cmdline").read_bytes()
                identified = True
                if raw_cmd:
                    argv0 = raw_cmd.split(b"\0", 1)[0].decode("utf-8", errors="ignore")
                    if Path(argv0).name.lower() in LINUX_APP_NAMES:
                        return True
            except (FileNotFoundError, ProcessLookupError):
                exited = True
            except OSError as err:
                if err.errno in (errno.ENOENT, errno.ESRCH):
                    exited = True
        if not identified and not exited:
            return True
    return False


def _macos_running():
    """Detect whether the Obsyc desktop client is running on macOS."""
    try:
        res = subprocess.run(
            ["/bin/ps", "-axo", "comm="],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    if res.returncode != 0:
        return True
    for line in res.stdout.splitlines():
        name = Path(line.strip()).name.lower()
        if name in LINUX_APP_NAMES:
            return True
    return False


def running():
    """Whether the app holds the config. Unknown counts as running, so writes stay safe."""
    if os.name == "nt":
        try:
            # tasklist can use the Windows code page even in Python's UTF-8 mode.
            # Only the ASCII image name is needed, so keep the output as bytes.
            res = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq Obsyc.exe", "/NH"],
                capture_output=True, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            return True
        if res.returncode != 0 or not res.stdout:
            return True
        return b"obsyc.exe" in res.stdout.lower()
    if sys.platform.startswith("linux"):
        return _linux_running()
    if sys.platform == "darwin":
        return _macos_running()
    return True


def _check_config_type(value, expected, field):
    if not isinstance(value, expected):
        raise ToolError(f"配置文件中的 {field} 格式不正确，请先用 Obsyc 检查配置。")


def load_config():
    if not shared.CONFIG.is_file():
        return None
    config = read_json(shared.CONFIG)
    # Keep missing fields compatible with older files, but never edit a malformed queue.
    _check_config_type(config, dict, "根节点")
    _check_config_type(config.get("settings", {}), dict, "settings")
    _check_config_type(config.get("globalOptionValues", {}), dict, "globalOptionValues")
    pages = config.get("instances", [])
    _check_config_type(pages, list, "instances")
    for i, page in enumerate(pages):
        path = f"instances[{i}]"
        _check_config_type(page, dict, path)
        tasks = page.get("tasks", [])
        _check_config_type(tasks, list, f"{path}.tasks")
        for j, task in enumerate(tasks):
            entry = f"{path}.tasks[{j}]"
            _check_config_type(task, dict, entry)
            _check_config_type(task.get("taskName", ""), str, f"{entry}.taskName")
            _check_config_type(task.get("optionValues", {}), dict, f"{entry}.optionValues")
    return config


_BACKUP_SECRETS = {"cdk", "cdkEncrypted", "githubPat", "githubPatEncrypted"}
_BACKUP_METADATA = {"cdkLast4", "cdkConfigured", "githubPatLast4", "githubPatConfigured"}


def _remove_legacy_webhooks(config):
    settings = config.get("settings")
    if not isinstance(settings, dict):
        return
    had_url = "runResultWebhook" in settings
    settings.pop("runResultWebhook", None)
    notification = settings.get("externalNotification")
    if not isinstance(notification, dict) or not isinstance(notification.get("configs"), list):
        return
    channels = notification["configs"]
    kept = [c for c in channels if not isinstance(c, dict) or c.get("type") != "legacyWebhook"]
    notification["configs"] = kept
    if not kept and (channels or had_url) and isinstance(notification.get("delivery"), dict):
        notification["delivery"]["enable"] = False


def _check_backup_inputs(config):
    """Use the editor's imported option schema for every persisted task container."""
    definitions = None
    for options in _option_groups(config):
        for key, saved in options.items():
            if not isinstance(saved, dict) or not saved.get("values"):
                continue
            if definitions is None:
                definitions = task_schema.load_interface()["options"]
            names = task_schema._password_field_names(definitions.get(key))
            encrypted = saved.get("encryptedValues")
            if isinstance(encrypted, dict):
                names.update(encrypted)
            inputs = saved["values"]
            if names and (not isinstance(inputs, dict) or any(inputs.get(name) not in ("", None) for name in names)):
                raise ToolError("旧配置含未迁移的密码输入，请先在桌面端检查并迁移。已移除的选项需使用匹配的版本处理。")


def _option_groups(config):
    # Match the host's migration scope. Future channel data is opaque.
    if not isinstance(config, dict):
        return
    if isinstance(config.get("globalOptionValues"), dict):
        yield config["globalOptionValues"]
    for container in ("instances", "recentlyClosed"):
        instances = config.get(container)
        if not isinstance(instances, list):
            continue
        for instance in instances:
            tasks = instance.get("tasks") if isinstance(instance, dict) else None
            if isinstance(tasks, list):
                for task in tasks:
                    if isinstance(task, dict) and isinstance(task.get("optionValues"), dict):
                        yield task["optionValues"]


def _prepare_backup(value, parent=""):
    """Keep local v2 envelopes for rollback, never copy legacy secrets."""
    if not parent:
        _check_backup_inputs(value)
    if isinstance(value, list):
        for item in value:
            _prepare_backup(item, parent)
    elif isinstance(value, dict):
        for key, child in list(value.items()):
            sensitive = (
                parent == "encryptedValues"
                or key in {"runResultWebhook", "appSecret", "headers", "body", "args"}
                or (key in {"sendKey", "botToken", "chatId", "messageThreadId", "deviceKey"} and parent == "configs")
                or (key == "url" and (parent != "proxy" or "@" in str(child)))
            )
            sealed = isinstance(child, str) and child.startswith("enc:v2:")
            secret = key in _BACKUP_SECRETS
            if child and (secret or (sensitive and not sealed)):
                raise ToolError("旧配置含无法完整备份的敏感字段，请先在桌面端保存配置并关闭软件，再重试。")
            if secret or key in _BACKUP_METADATA:
                del value[key]
            else:
                _prepare_backup(child, key)


def _display_backup_path(backup: Path) -> str:
    """Format backup path safely even when DATA_DIR lives outside ROOT (e.g. OBSYC_DATA_DIR / macOS .app)."""
    for base in (shared.ROOT, shared.DATA_DIR):
        try:
            return str(backup.relative_to(base))
        except ValueError:
            pass
        try:
            return str(backup.resolve().relative_to(base.resolve()))
        except (OSError, ValueError):
            continue
    return str(backup)


def _discard_file(path: Path):
    # Cleanup must neither mask a write error nor prompt a retry after a successful replace.
    with suppress(OSError):
        path.unlink()


def save_config(config):
    """Back up, then replace in one step, so a failure leaves the old file intact."""
    shared.BACKUPS.mkdir(parents=True, exist_ok=True)
    backup = shared.BACKUPS / f"mxu-Obsyc-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}.json"
    previous = read_json(shared.CONFIG)
    _remove_legacy_webhooks(previous)
    _prepare_backup(previous)
    # Same-second suffixes are random. Reserve the current rollback even if the clock went back.
    history = [p for p in shared.BACKUPS.glob("mxu-Obsyc-*.json") if p != backup]
    if len(history) >= shared.MAX_BACKUPS:
        history.sort(key=lambda p: (p.lstat().st_mtime_ns, p.name), reverse=True)
    with ExitStack() as rollback:
        handle, temp = tempfile.mkstemp(dir=shared.CONFIG.parent, prefix=".mxu-ai-", suffix=".json")
        rollback.callback(_discard_file, Path(temp))
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            _remove_legacy_webhooks(config)
            json.dump(config, stream, ensure_ascii=False, indent=2)
        with backup.open("x", encoding="utf-8") as snapshot:
            rollback.callback(_discard_file, backup)
            json.dump(previous, snapshot, ensure_ascii=False, indent=2)
        os.replace(temp, shared.CONFIG)
        rollback.pop_all()
    for old in history[shared.MAX_BACKUPS - 1:]:
        _discard_file(old)
    return _display_backup_path(backup)


@contextmanager
def _host_lock(*, create):
    """Share AppConfigState's nonblocking writer lock, even across config replacement."""
    path = shared.CONFIG.with_name("host.lock")
    with ExitStack() as stack:
        try:
            handle = stack.enter_context(path.open("a+b" if create else "r+b"))
            if os.name == "nt":
                import msvcrt
                # Rust locks the entire file, including byte zero of an empty file.
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError:
            # Probing an unused data directory must not create a lock file.
            if create:
                raise ToolError("配置目录不存在，请先完成首次设置。") from None
        except (OSError, ImportError) as exc:
            raise ToolError("无法锁定配置。请确认桌面端、无头服务或其他写入操作未占用该目录，并检查目录权限。") from exc
        # Only translate lock failures above. Propagate errors from the tool itself.
        yield


def config_in_use():
    try:
        with _host_lock(create=False):
            return False
    except ToolError:
        return True


@contextmanager
def writable_config():
    if not shared.ALLOW_WRITE:
        raise ToolError("当前是只读模式。请让用户在「设置 → 远程与外部接入 → AI 助手」开启写入，并用新命令重新添加 MCP。")
    if running():
        raise ToolError("Obsyc 正在运行，它保存时会覆盖修改。请让用户先关闭软件，然后重试。")
    if not shared.CONFIG.is_file():
        raise ToolError("还没有配置文件。请先打开一次 Obsyc，完成首次设置后关闭，再继续。")
    with _host_lock(create=True):
        config = load_config()
        if not isinstance(config, dict):
            raise ToolError("配置文件不存在或格式不正确，请先用 Obsyc 检查配置。")
        yield config
