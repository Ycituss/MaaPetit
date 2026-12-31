"""A pipeline node finds its action: ``main`` registers it.

A misspelt name or a forgotten import only shows when a player starts the task, so both are looked for here. What is registered is
asked of ``main`` itself, in a process of its own: other tests load modules that ``main`` may have forgotten.
"""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "src" / "obsyc" / "agent"
ASK = ("import json, obsyc.agent.main; from obsyc.agent import registration as r; "
       "print(json.dumps({'custom_action': [*r._ACTION_TYPES], 'custom_recognition': [*r._RECOGNITION_TYPES]}))")


def _lost(nodes: dict[str, dict], registered: dict[str, list[str]]) -> list[str]:
    """The nodes that name something which ``main`` does not register, and where that stands."""
    problems = []
    for node, fields in nodes.items():
        for key, known in registered.items():
            name = fields.get(key) if isinstance(fields, dict) else None
            if name is not None and name not in known:
                there = [path.relative_to(AGENT).as_posix() for path in AGENT.rglob("*.py") if f'"{name}"' in path.read_text(encoding="utf-8")]
                problems.append(f"{node} names {name}, " + (f"but main does not import {', '.join(there)}" if there else "which nothing registers"))
    return problems


def test_every_node_names_an_action_that_main_registers():
    asked = subprocess.run([sys.executable, "-X", "utf8", "-c", ASK], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert asked.returncode == 0, asked.stderr
    registered = json.loads(asked.stdout.splitlines()[-1])
    nodes = {f"{path.name}: {node}": fields for path in (ROOT / "resource" / "pipeline").glob("**/*.json")
             for node, fields in json.loads(path.read_text(encoding="utf-8")).items()}
    assert _lost(nodes, registered) == []

    # Whatever way it was registered, it is there. One that is misspelt or not imported is not.
    known = registered["custom_action"][0]
    without = {**registered, "custom_action": registered["custom_action"][1:]}
    assert _lost({"A": {"custom_action": known}, "B": {"recognition": "OCR"}}, registered) == []
    assert "which nothing registers" in _lost({"A": {"custom_action": f"{known}x"}}, registered)[0]
    assert "but main does not import" in _lost({"A": {"custom_action": known}}, without)[0]
