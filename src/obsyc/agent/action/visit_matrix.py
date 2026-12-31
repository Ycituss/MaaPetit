"""Inline neighbor plan and per-account daily visit ledger."""

import base64
import json
import re
import secrets
from dataclasses import dataclass
from functools import cached_property

import cv2

from obsyc.agent.account_state import account_state_path, load_account_state
from obsyc.agent.daily.catalog import RESIDENT_NAME_ALIASES
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.file_io import locked_store, read_stored, save_stored
from obsyc.paths import app_root

TASKS = {"special": "友邻能力", "chat": "闲聊", "gift": "送礼"}
REMOVED = frozenset(("幻雪", "纳蕾娜", "纳蕾那", "巴彦"))
EXCLUDED = frozenset(("墨尔斯", "格连", "艾莎莎尼", "莫白", "鹊可")) | REMOVED
BLOCKED = {"已接受", "完成", "已达上限", "待核实"}


def canonical(name):
    return next((key for key, variants in RESIDENT_NAME_ALIASES.items() if name in variants), name)


def account():
    return str(load_account_state().get("current_uid") or "default")


@dataclass(frozen=True)
class Neighbor:
    key: str
    menu: list[dict[str, str]]
    ability: str | None


def _action_params(case):
    return case["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]


def _load_roster():
    """Resolve neighbors against the task options, never past account records."""
    root = app_root()
    options = json.loads((root / "tasks/Routine.json").read_text("utf-8-sig"))["option"]
    labels = json.loads((root / "resource/i18n/zh_cn.json").read_text("utf-8-sig"))
    roster = {}
    for case in options["NpcVisit_Target"]["cases"]:
        key = case["name"]
        row = options.get("NpcVisit_Row_" + key)
        if not row:
            continue
        name = canonical(_action_params(case)["target_mode"])
        if name in EXCLUDED:
            continue
        ability = next((labels[c["label"].removeprefix("$")] for c in row["cases"] if c["name"] == "special"), None)
        menu = [{"id": c["name"], "label": labels.get(c["label"].removeprefix("$"), c["label"]),
                 **_action_params(c)} for c in options["NpcVisit_Strategy_" + key]["cases"]]
        roster[name] = Neighbor(key, menu, ability)
    return roster


def gift_settings(menu, selection):
    choice = selection.get("choice", "budget")
    item = next((entry for entry in menu if entry["id"] == choice), None)
    if item is None:
        raise ValueError("礼物不在这位友邻的可选范围内")
    result = {"gift_strategy": item["gift_strategy"]}
    if item["gift_strategy"] == "custom":
        text = str(selection.get("custom", "")).strip()
        if not text or text == "{gift_name}" or len(text) > 100:
            raise ValueError("请填写礼物的完整名称")
        result["gift_name"] = text
    elif "gift_name" in item:
        result["gift_name"] = item["gift_name"]
    return result


class Ledger:
    def __init__(self):
        self.path = account_state_path().with_name("neighbor_visits.json")
        self.uid = account()
        self.gift_positions = {}
        self.invitations = {}
        self.day = server_day_key()
        self.reservations = {}
        self._stamp = None
        self.data = self._load()

    def refresh(self):
        # UI edits replace the file atomically. Reload before each new action.
        if self._stamp != self._file_stamp():
            self.data = self._load()

    def _file_stamp(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def owns_submission(self, name, task):
        self.refresh()
        token = self.reservations.get((canonical(name), task))
        entry = self.result(name, task)
        return bool(token and entry.get("reservation") == token and entry.get("status") == "待核实")

    def _load(self):
        stamp = self._file_stamp()
        store = read_stored(self.path, "友邻日报", {}) if stamp is not None else {}
        self._stamp = stamp
        self.store = store
        data = store.setdefault(self.uid, {"days": {}, "people": {}, "plan": {}})
        data["days"].setdefault(self.day, {})
        return data

    @cached_property
    def roster(self):
        return _load_roster()

    def update(self, edit):
        with locked_store(self.path.with_suffix(".lock"), "友邻日报"):
            if not self.valid():
                return False
            self.data = self._load()
            if edit(self.data) is False:
                return False
            for key in sorted(self.data["days"])[:-14]:
                del self.data["days"][key]
            save_stored(self.path, "友邻日报", self.store)
            return True

    def valid(self):
        return self.day == server_day_key() and self.uid == account()

    def result(self, name, task):
        if task == "invite":
            return self.invitations.get(canonical(name), {})
        entry = self.data["days"][self.day].get(canonical(name), {}).get(task, {})
        if task == "request" and entry.get("status") in ("完成", "跳过"):
            return dict(entry, status="已接受" if entry["status"] == "完成" else "未刷新")
        return entry

    def note_stones(self, count):
        """Persist absolute daily progress without releasing a live submission."""
        name, task = "热贝尔", "special"
        if not 0 <= count <= 3:
            return
        token = self.reservations.get((name, task))

        def edit(data):
            row = data["days"][self.day].setdefault(name, {})
            entry = row.setdefault(task, {"status": "未执行", "reason": "今日开石次数"})
            if entry.get("reservation") != token or count <= entry.get("stone_count", -1):
                return False
            entry["stone_count"] = count
            if not token and entry["status"] not in BLOCKED and 0 < count < 3:
                entry["status"] = "部分完成"
            return True

        self.update(edit)

    def record(self, name, task, status, reason, *, submitted=False):
        """Recheck under lock. Only the submitter may finalize a pending action."""
        name = canonical(name)
        token = self.reservations.get((name, task))

        def edit(data):
            row = data["days"][self.day].setdefault(name, {})
            current = row.get(task, {})
            if task != "invite":
                if submitted:
                    if not token or current.get("reservation") != token or current.get("status") != "待核实":
                        return False
                elif current.get("status") in BLOCKED:
                    return False
            row[task] = {"status": status, "reason": reason}
            if (name, task) == ("热贝尔", "special") and "stone_count" in current:
                row[task]["stone_count"] = current["stone_count"]
            return True

        saved = self.update(edit)
        if saved and task == "invite":
            self.invitations[name] = {"status": status, "reason": reason}
        if saved:
            self.reservations.pop((name, task), None)
        return saved

    def reserve(self, name, task):
        name = canonical(name)
        token = secrets.token_hex(12)

        def edit(data):
            row = data["days"][self.day].setdefault(name, {})
            if row.get(task, {}).get("status") in BLOCKED:
                return False
            current = row.get(task, {})
            row[task] = {"status": "待核实", "reason": "操作已准备提交，中断后不自动重试",
                         "reservation": token}
            if "stone_count" in current:
                row[task]["stone_count"] = current["stone_count"]
            return True

        if not self.update(edit):
            return False
        self.reservations[name, task] = token
        return True

    def profiles(self, changes):
        def edit(data):
            changed = False
            for name, fields in changes.items():
                profile = data["people"].setdefault(canonical(name), {})
                if any(profile.get(k) != v for k, v in fields.items()):
                    profile.update(fields)
                    changed = True
            return changed
        return self.update(edit)

    def profile(self, name, **fields):
        return self.profiles({name: fields})

    @staticmethod
    def portrait(frame, x, y, hs, vs):
        cx, cy = round(x * hs), y
        rx, ry = round(34 * hs), round(34 * vs)
        crop = frame[cy-ry:cy+ry, cx-rx:cx+rx, :3]
        if crop.size:
            ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (68, 68)))
            if ok:
                return base64.b64encode(buf).decode("ascii")
        return None

    def snapshot(self):
        self.data = self._load()
        return dict(day=self.day, names=list(self.roster),
                    menus={name: n.menu for name, n in self.roster.items()},
                    specials={name: n.ability for name, n in self.roster.items() if n.ability},
                    gifts=self.data.get("gifts", {}), people=self.data["people"], plan=self.data["plan"],
                    today=self.data["days"][self.day], default=self.uid == "default")

    def inline_plan(self, params):
        """Use this run's selected rows in UI order. Only profile edits persist here."""
        rows = params.get("visit_rows", {})
        levels = params.get("visit_levels", {})
        plan, profiles, gifts = {}, {}, {}
        for name, neighbor in self.roster.items():
            key = neighbor.key
            row = rows.get(key, {})
            selected = tuple(task for task in TASKS if row.get(task) is True)
            if "special" in selected and not neighbor.ability:
                raise ValueError(f"{name}的友邻能力暂未接入")
            if selected:
                plan[name] = selected
                if "gift" in selected:
                    gifts[name] = gift_settings(neighbor.menu, row)
            level = str(levels.get(key, "")).strip()
            if level and level != "{" + key + "}":
                if not re.fullmatch(r"[0-9]{1,2}", level):
                    raise ValueError(f"{name}的亲密度请填一至两位数字或留空")
                profiles[name] = {"level": level}
        if not plan:
            raise ValueError("请在友邻表格中至少勾选一项任务")
        if profiles:
            self.profiles(profiles)
        return plan, gifts

    def save(self, payload):
        allowed = self.roster
        gifts = {}
        plan = {}
        for name, tasks in payload["plan"].items():
            if name not in allowed or not isinstance(tasks, list):
                raise ValueError
            if any(t not in TASKS or (t == "special" and not allowed[name].ability) for t in tasks):
                raise ValueError
            if tasks:
                plan[name] = list(dict.fromkeys(tasks))
                if "gift" in tasks:
                    selection = payload.get("gifts", {}).get(name, {})
                    gifts[name] = gift_settings(allowed[name].menu, selection)

        levels = payload["levels"]
        for name, level in levels.items():
            if name not in allowed or not re.fullmatch(r"[0-9]{0,2}", level):
                raise ValueError("无效的友邻或亲密度")

        def edit(data):
            data["plan"] = plan
            data["gifts"] = gifts
            for name, level in levels.items():
                data["people"].setdefault(name, {})["level"] = level

        self.update(edit)
