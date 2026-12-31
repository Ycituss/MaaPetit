"""The agent's packages on the layered framework, found by their folders: every test of theirs also asks a new one, without a
line about it here or there."""

from collections.abc import Mapping
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "src" / "obsyc" / "agent"
FEATURES = tuple(sorted(path.parent.name for path in AGENT.glob("*/wiring")))  # a feature assembles its tasks there
PACKAGES = ("layers", "shared", *FEATURES)


def modules(*layers: str) -> list[Path]:
    """The modules of these layers in every package, also in the parts of one (``cooking/slots/l3``); without a layer all there are
    in the packages."""
    return sorted(path for package in PACKAGES for path in (AGENT / package).rglob("*.py")
                  if not layers or any(layer in layers for layer in path.relative_to(AGENT / package).parts[:-1][:2]))


def registered_tasks() -> dict[str, Any]:
    """The tasks of the features, by the name of the action that starts each: what is registered, wherever that stands and
    whatever its functions are called."""
    from obsyc.agent.registration import _ACTION_TYPES

    for path in modules():
        importlib.import_module(".".join(path.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__"))
    return {name: action for name, action in _ACTION_TYPES.items() if action.__module__.split(".")[2] in FEATURES}


NO_SETTING = "a setting that no task has"  # to see whether a task refuses what it does not know


def start(action: Any, params: Mapping[str, Any], ops: Any) -> tuple[Any, int]:
    """Run a registered task over a stand-in for L1, as its callback does, without the session around it. Returns what the task
    answers, and how many adapters it made."""
    from obsyc.agent.layers.l1 import runtime_adapter

    with patch.object(runtime_adapter, "runtime_ops", return_value=ops) as adapter:
        answer = action.run.__wrapped__(action(), object(), SimpleNamespace(custom_action_param=params))
    return answer, adapter.call_count
