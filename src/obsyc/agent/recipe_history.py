"""Cooking exploration: recipe history."""
import hashlib
import json
from obsyc.paths import app_root


def history_path(uid):
    if not uid.startswith("uid") or not uid[3:].isdecimal() or len(uid) < 9:
        return None
    from obsyc.agent.runtime_paths import data_directory

    key = hashlib.sha256(uid.encode()).hexdigest()[:20]
    return data_directory(app_root()) / "config" / "recipe_history" / (key + ".json")


def load_names(path):
    if not path.exists():
        return set()
    names = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("菜谱记录格式错误")
    return set(names)


def save_names(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(names), ensure_ascii=False), encoding="utf8")
    tmp.replace(path)
