"""Localized cooking overlays. Keep identifiers, recognition and task records in game language."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import locale

from obsyc.agent.client_config import mxu_config
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root


def account_text(key: str | None) -> str:
    """Whose record it is, for the log and the window beside the game."""
    return "当前账号" if key is not None and key.startswith("CN:") else "默认记录（未识别到账号）"


@dataclass(frozen=True)
class CookingText:
    words: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls) -> CookingText:
        root = app_root()
        try:
            settings = (mxu_config(root) or {}).get("settings")
            language = settings.get("language", "system") if isinstance(settings, dict) else "system"
            if language == "system":
                language = locale.getlocale()[0] or ""
            code = str(language).replace("_", "-").lower()
            if code in {"zh", "zh-cn", "zh-hans", "zh-sg"}:
                return cls()
            data = root / "resource" / "data"
            bundle = json.loads((data / "cooking_overlay.json").read_text(encoding="utf-8"))
            if code.startswith(("zh-tw", "zh-hk", "zh-mo", "zh-hant")):
                language = "zh-TW"
            else:
                prefix = code.split("-")[0]
                prefix = {"vietnamese": "vi", "english": "en", "japanese": "ja", "korean": "ko"}.get(prefix, prefix)
                language = next((lang for lang in bundle["languages"] if lang.startswith(prefix + "-")), None)
            if not language:
                return cls()
            index = bundle["languages"].index(language)
            words = {
                key: row[index] for key, row in bundle["messages"].items()
                if index < len(row) and row[index] and row[index].strip()
            }
            # Source checkouts read the same names used by React. Releases include a small subset.
            packed = data / "cooking_names.json"
            if packed.is_file():
                names = json.loads(packed.read_text(encoding="utf-8"))[language]
            else:
                source = bundle["handbooks"][language]
                path = root / "client/src/data/handbook" / f"{source}.json"
                names = json.loads(path.read_text(encoding="utf-8"))["names"]
            return cls({**names, **words})
        except TaskStopped:
            raise
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            return cls()

    def __call__(self, source: str, **values: object) -> str:
        template = self.words.get(source, source)
        if not values:
            return template
        try:
            return template.format(**values)
        except (KeyError, ValueError, IndexError):
            return source.format(**values)

    def detail(self, source: str, fallback: str = "详见日志") -> str:
        """Keep dynamic details visible even if the agent has no matching translation."""
        if not self.words:
            return source
        if source in self.words:
            return self.words[source]
        return f"{self(fallback)} · {source}"
