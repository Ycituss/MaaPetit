"""Shared synthetic snapshots. No live configuration, OS store or services."""
import json
from pathlib import Path

import pytest

from obsyc import mcp
from obsyc.mcp import shared

FIXTURE = Path(__file__).resolve().parents[1] / "client" / "tests" / "credentialBoundaries.json"


def test_query_masks_passwords_but_retains_public_fields():
    sample = json.loads(FIXTURE.read_bytes())
    for case in sample["forms"]:
        view = mcp._redact_option_value(sample["definition"], case["value"])
        assert "encryptedValues" not in view
        assert view["values"] == {"label": "visible", "pin": "" if case["name"] == "empty" else "[REDACTED]"}
        assert view["configuredSecrets"]["pin"] == (case["name"] != "empty")


def test_local_rollback_retains_envelopes_and_refuses_proxy_userinfo(tmp_path, monkeypatch):
    sample = json.loads(FIXTURE.read_bytes())
    path = tmp_path / "config.json"
    monkeypatch.setattr(shared, "CONFIG", path)
    monkeypatch.setattr(shared, "BACKUPS", tmp_path / "history")
    monkeypatch.setattr(shared, "DATA_DIR", tmp_path)
    settings = sample["settings"]
    path.write_text(json.dumps({"settings": settings}), encoding="utf-8")
    backup = tmp_path / mcp.save_config({})
    saved = json.loads(backup.read_bytes())["settings"]
    assert saved["externalNotification"] == settings["externalNotification"]
    assert saved["mirrorChyan"] == {}
    path.write_text(json.dumps({"settings": {"proxy": sample["proxy"]}}), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(mcp.ToolError):
        mcp.save_config({})
    assert path.read_bytes() == before
    assert list(shared.BACKUPS.iterdir()) == [backup]
