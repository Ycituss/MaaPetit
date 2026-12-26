"""Inventory recognition and the lifecycle of the Windows overlay task."""
from inspect import unwrap
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

from maapetit.agent.action import item_labels


def test_item_labels_offline():
    script = Path(__file__).resolve().parents[1] / "scripts" / "item_labels" / "test_collection.py"
    subprocess.run([sys.executable, "-B", "-I", str(script)], check=True, timeout=60)


@pytest.fixture
def host(tmp_path, monkeypatch):
    runtime = Mock(stopped=False)
    monkeypatch.setattr(item_labels, "Runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(item_labels, "app_root", lambda: tmp_path)
    folder = tmp_path / "item-labels"
    folder.mkdir()
    with patch.object(item_labels.subprocess, "Popen") as launch:
        yield runtime, folder / "ItemLabels.exe", launch


def run_task():
    # Exercise the actual action without a game, telemetry or an active task session.
    return unwrap(item_labels.ItemLabels.run)(None, None, None)


def test_missing_host_does_not_launch(host):
    _, _, launch = host
    assert run_task() is False
    launch.assert_not_called()


@pytest.mark.parametrize(("code", "expected"), [(0, True), (3, True), (1, False)])
def test_host_exit_status(host, code, expected):
    _, exe, launch = host
    exe.touch()
    child = launch.return_value
    child.poll.return_value = child.returncode = code
    assert run_task() is expected
    launch.assert_called_once_with([str(exe), "--maa"], cwd=exe.parent, stdin=subprocess.PIPE)
    child.stdin.close.assert_called_once_with()
    child.terminate.assert_not_called()


def test_stopping_closes_pipe_and_propagates_stop(host):
    runtime, exe, launch = host
    exe.touch()
    child = launch.return_value

    def stop():
        runtime.stopped = True
        return None

    child.poll.side_effect = stop
    with pytest.raises(item_labels.TaskStopped):
        run_task()
    child.stdin.close.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=3)
    child.terminate.assert_not_called()
