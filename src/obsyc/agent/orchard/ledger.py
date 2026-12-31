"""同一账号与游戏日共用树位记录。"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from ..account_state import account_state_lock, account_state_path
from ..file_io import write_json
from . import OrchardError, Point, Tree
from .harvest import HarvestLog
from .map import update_progress


def orchard_dir() -> Path:
    """默认跟随当前配置目录。便携测试包仍可把地图和记录放在独立的数据目录。"""
    value = os.environ.get("OBSYC_ORCHARD_DIR", "").strip()
    return Path(value).resolve() if value else account_state_path().parent / "orchard"


def _locked() -> AbstractContextManager[None]:
    """树位记录和账号状态共用一把锁，存不下时说的是树位记录。"""
    return account_state_lock(label="当日树位记录")


def _account_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class Ledger:
    """输入前持久化预留次数。每日按当前账号和参考地图坐标合并相邻树位。"""
    def __init__(self, folder: Path, uid: str, day_key: Callable[[], str]):
        if not uid or not uid.isascii() or not uid.isdigit():
            raise OrchardError("未确认游戏账号，停止输入")
        self._day_key = day_key
        self.day = day_key()
        self._deferred: set[str] = set()
        self.folder = folder
        self.account = _account_hash(f"CN:{uid}")
        self.file = folder / f"daily-{self.account}.json"
        self._bare = folder / f"daily-{_account_hash(uid)}.json"
        self._anonymous = folder / f"daily-{_account_hash('default')}.json"

    def _load(self, path: Path) -> dict[str, Any]:
        if self.day != self._day_key():
            raise OrchardError("游戏日发生变化，请重新启动任务")
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf8"))
                if data["day"] == self.day:
                    rows = data["trees"]
                    for key, n in rows.items():
                        x, y = map(int, key.split(","))
                        if key != f"{x},{y}" or type(n) is not int or not 1 <= n <= 3:
                            raise ValueError("无效的树位或次数")
                    for key, (origin, side) in data.get("returns", {}).items():
                        if key not in rows or not isinstance(origin, str) or type(side) is not int or side not in (-1, 0, 1):
                            raise ValueError("无效的待捡记录")
                    for key, (origin, status, wood) in data.get("results", {}).items():
                        if (key not in rows or not isinstance(origin, str) or type(wood) is not int or wood < 0
                                or status not in ("verified", "partial", "unconfirmed", "no_receipt")):
                            raise ValueError("无效的木材记录")
                    return data
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise OrchardError("当日树位记录损坏，停止输入以免重复挥斧") from error
        return {"day": self.day, "trees": {}}

    def _read(self) -> dict[str, Any]:
        data = self._load(self.file)
        # 同一账号的旧记录可能使用纯数字 UID，合并时以新账本的复查状态为准。
        if self._bare.exists():
            legacy = self._load(self._bare)
            for name in ("trees", "results", "returns"):
                if name in legacy:
                    data[name] = legacy[name] | data.get(name, {})
        return data

    @staticmethod
    def _tree_key(rows: dict[str, int], center: Point) -> str:
        """重扫和补标共用与选树页一致的开区间半径，优先最近的已登记树位。"""
        nearest = f"{round(center.x)},{round(center.y)}"
        radius = 12.
        for key in rows:
            x, y = map(int, key.split(","))
            distance = center.distance(Point(x, y))
            if distance < radius:
                nearest, radius = key, distance
        return nearest

    def sync(self, token: str, book: HarvestLog) -> None:
        """把凭证和待补捡状态与次数放在同一份每日快照中，不按扫描次数生成文件。"""
        if not book.attempts:
            return
        with _locked():
            data = self._read()
            results = data.setdefault("results", {})
            pending = data.setdefault("returns", {})
            for a in book.attempts:
                if not a.reserved:
                    continue
                key = self._tree_key(data["trees"], a.tree.center)
                if key not in data["trees"]:
                    raise OrchardError("找不到本棵的预留记录，请核对当前账号和游戏日")
                results[key] = [token, a.status, a.wood]
                # 收到木材时可能仍有掉落，只有现场复核才能结清。0 表示已复核。
                if a.hit:
                    pending.setdefault(key, [token, a.tree.side])
            write_json(self.file, data)

    def defer(self, tree: Tree) -> None:
        """已登记的待办留到下次启动，避免本轮不断折返。"""
        self._deferred.add(tree.name)

    def has_deferred(self) -> bool:
        return bool(self._deferred)

    def returns(self, token: str, trees: list[Tree], remaining: dict[str, Point]) -> list[Tree]:
        """只复查当前选区、当前底图和游戏日内已预留的目标，按登记的反序折返。"""
        with _locked():
            data = self._read()
            rows = data["trees"]
            selected = {self._tree_key(rows, t.center): t for t in trees
                        if t.name not in remaining and t.name not in self._deferred}
            result = []
            for key, (origin, side) in reversed(data.get("returns", {}).items()):
                if origin == token and side in (-1, 1) and key in selected and rows.get(key):
                    t = selected[key]
                    result.append(Tree(t.name, t.center, side, t.spacing))
            return result

    def selection_status(self, token: str, trees: list[Tree]) -> tuple[set[str], set[str]]:
        """分开返回当日尝试过、在本张地图上已有木材凭证的树位。"""
        with _locked():
            data = self._read()
            anonymous = self._load(self._anonymous)["trees"]
            attempted: set[str] = set()
            verified: set[str] = set()
            used: set[str] = set()
            for tree in trees:
                key = self._tree_key(data["trees"], tree.center)
                if key not in data["trees"]:
                    # 旧匿名预留只用于防重，不分配到账或补捡记录。
                    if self._tree_key(anonymous, tree.center) in anonymous:
                        attempted.add(tree.name)
                    continue
                if key in used:
                    raise OrchardError("两个选中点匹配到同一棵已登记的树，请重新选择")
                used.add(key)
                attempted.add(tree.name)
                origin, status, wood = data.get("results", {}).get(key, ("", "", 0))
                if origin == token and status in ("verified", "partial") and wood > 0:
                    verified.add(tree.name)
            return attempted, verified

    def checked(self, token: str, tree: Tree) -> None:
        with _locked():
            data = self._read()
            key = self._tree_key(data["trees"], tree.center)
            if key not in data["trees"]:
                raise OrchardError("折返目标缺少当日记录")
            data.setdefault("returns", {})[key] = [token, 0]
            write_json(self.file, data)

    def refresh_picker(self, token: str) -> None:
        with _locked():
            data = self._read()
            results = data.get("results", {})
            markers: list[list[object]] = []
            for key, reserved in data["trees"].items():
                if reserved:
                    x, y = map(int, key.split(","))
                    origin, status, wood = results.get(key, (token, "reserved", 0))
                    if origin != token:
                        status, wood = "reserved", 0
                    markers.append([x, y, status, wood])
            update_progress(self.folder, token, self.day, markers, legend={
                "verified": ("已到账", "Wood received"),
                "partial": ("部分命中且已到账", "Partial hit, wood received"),
                "no_receipt": ("命中未到账", "Hit, no wood verified"),
                "unconfirmed": ("已尝试，未确认命中", "Hit not confirmed"),
                "reserved": ("已预留", "Reserved"),
            })

    def count(self, tree: Tree) -> int:
        with _locked():
            rows = self._read()["trees"]
            return int(rows.get(self._tree_key(rows, tree.center), 0))

    def reserve_remaining(self, tree: Tree, uid: str | None) -> int:
        """在同一把锁内核对当日剩余额度并落盘，输入中断也不重放。"""
        if not uid or _account_hash(f"CN:{uid}") != self.account:
            raise OrchardError("无法确认仍为同一游戏账号，未挥斧")
        with _locked():
            data = self._read()
            rows = data["trees"]
            key = self._tree_key(rows, tree.center)
            anonymous = self._load(self._anonymous)["trees"]
            if self._tree_key(anonymous, tree.center) in anonymous:
                raise OrchardError("旧版已匿名预留此树位，今天不再挥斧")
            remaining = 3 - int(rows.get(key, 0))
            if remaining <= 0:
                raise OrchardError("此树位已达到当日上限")
            rows[key] = 3
            write_json(self.file, data)
            return remaining
