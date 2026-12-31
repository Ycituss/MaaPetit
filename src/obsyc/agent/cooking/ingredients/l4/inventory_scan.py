"""扫描料理库存（重构版）: every ingredient stack that free cooking lists, and how many are in it.

Plan: free cooking → see whose it is → 全部 → read the list top to bottom.
The game is looked at and scrolled. A stack whose icon is not recognised is selected to read its
name and taken out of the tray again; no ingredient is used.

The result goes to ``cache/inventory-scan.json`` (``task_report``), and the host puts it into the inventory.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from obsyc.agent.cooking.catalog import RANK_COLOURS
from obsyc.agent.cooking.collected import not_collected
from obsyc.agent.cooking.ingredients.l3.ingredient_list import LIST_COLUMNS, Cell, IngredientListMacros, PageReading
from obsyc.agent.cooking.names import MaterialIndex
from obsyc.agent.cooking.text import CookingText, account_text
from obsyc.agent.diagnostics import save_image
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l3.coverage import Covered, Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_params import read_session, refuse_unknown
from obsyc.agent.layers.l4.task_report import run_task
from obsyc.agent.runtime_paths import cache_path, data_directory
from obsyc.agent.shared.l4.reading import KeptReport
from obsyc.paths import app_root

LABEL = "库存扫描"
MAX_PICTURES = 30  # saved per run


def report_path() -> Path:
    return cache_path("inventory-scan.json")


class InventoryReport(KeptReport):
    """What this scan reports, in the words of the record (``shared.inventory``): ``items``, how many there are at each star level by
    the id of the material, and ``unresolved``, the stacks that were seen and not fully read. ``whole``: the list was seen from its top
    to its end, so nothing else is there. All of it is there in the end, or nothing: a scan that fails changes nothing."""

    def __init__(self, session: str, path: Path | None = None):
        super().__init__(LABEL, session, path or report_path())
        self.whole = False
        self.items: Mapping[str, list[int]] = {}
        self.unresolved: list[dict[str, object]] = []

    def found(self) -> dict[str, Any]:
        return {**super().found(), "whole": self.whole, "items": self.items, "unresolved": self.unresolved}

    def read(self, covered: Covered[InventoryScan]) -> None:
        scan = covered.all if isinstance(covered, Whole) else covered.seen
        self.whole, self.items, self.unresolved = isinstance(covered, Whole), scan.items, scan.unresolved


@dataclass(frozen=True)
class Failure:
    """A stack whose icon or count was not read, the first time it shows up."""

    kind: str  # "icon" or "count"
    key: tuple[object, ...]  # the stack's slot (row, column) in the list
    label: str
    image: Frame | None = field(compare=False, repr=False)


def _stars(stars: int) -> str:
    return f"{stars} 星" if stars else ""


@dataclass
class Stack:
    """What the pages say about one slot of the list. Two readings that disagree are not guessed between."""

    rank: int
    stars: int
    name: str | None
    count: int | None
    conflict: str | None = None  # why two readings could not be merged

    def merge(self, cell: Cell) -> None:
        if cell.rank != self.rank:
            self.conflict = "品质不同"
        if self.name is None:
            self.name = cell.name
        elif cell.name is not None and cell.name != self.name:
            self.conflict = f"名字不同（{self.name} / {cell.name}）"
        if not self.stars:
            self.stars = cell.stars
        elif cell.stars and cell.stars != self.stars:
            self.conflict = f"星级不同（{self.stars} / {cell.stars}）"
        if self.count is None:
            self.count = cell.count
        elif cell.count is not None and cell.count != self.count:
            self.conflict = f"数量不同（{self.count} / {cell.count}）"

    @property
    def read(self) -> bool:
        return self.conflict is None and self.name is not None and self.count is not None


@dataclass
class InventoryTally:
    """Stacks seen across overlapping pages, one per slot of the list.

    A stack shown on two pages has one slot, so the overlap is counted once and two stacks
    that look alike (same ingredient, stars and quality) are both counted.
    """

    stacks: dict[tuple[int, int], Stack] = field(default_factory=dict)
    pictures: dict[tuple[int, int], Frame] = field(default_factory=dict)
    reported: set[tuple[int, int]] = field(default_factory=set)
    pages: int = 0

    def add(self, reading: PageReading) -> list[Failure]:
        """Record a page; return stacks that failed for the first time."""
        self.pages = max(self.pages, reading.page)
        new: list[Failure] = []
        for cell, slot in zip(reading.cells, reading.slots):
            stack = self.stacks.get(slot)
            if stack is None:
                stack = self.stacks[slot] = Stack(cell.rank, cell.stars, cell.name, cell.count)
            else:
                stack.merge(cell)
            if cell.image is not None and slot not in self.pictures:
                self.pictures[slot] = cell.image
            if stack.read or slot in self.reported:
                continue
            self.reported.add(slot)
            detail = "、".join(filter(None, [f"{RANK_COLOURS[stack.rank]}底", _stars(stack.stars)]))
            if stack.conflict:
                label = f"一格食材两次读到的{stack.conflict}（{detail}）"
                new.append(Failure("count", slot, label, self.pictures.get(slot)))
            elif stack.name is None:
                count = "" if stack.count is None else f"，数量 {stack.count}"
                new.append(Failure("icon", slot, f"一格食材图标没认出（{detail}{count}）", self.pictures.get(slot)))
            else:
                stars = f"（{_stars(stack.stars)}）" if stack.stars else ""
                new.append(Failure("count", slot, f"{stack.name}{stars}的数量没读清", self.pictures.get(slot)))
        return new

    @property
    def named(self) -> int:
        return sum(stack.read for stack in self.stacks.values())

    @property
    def failed(self) -> int:
        return len(self.stacks) - self.named

    @property
    def unnamed(self) -> int:
        return sum(stack.conflict is None and stack.name is None for stack in self.stacks.values())

    @property
    def uncounted(self) -> int:
        return sum(stack.conflict is None and stack.name is not None and stack.count is None
                   for stack in self.stacks.values())

    @property
    def conflicts(self) -> int:
        return sum(stack.conflict is not None for stack in self.stacks.values())

    def gaps(self) -> list[tuple[int, int]]:
        """Slots before the last stack seen that no page showed whole: a stack the rings missed."""
        if not self.stacks:
            return []
        last = max(self.stacks)
        return [(row, column) for row in range(last[0] + 1) for column in range(LIST_COLUMNS)
                if (row, column) < last and (row, column) not in self.stacks]

    def open_pictures(self) -> list[Frame]:
        """Pictures of stacks that are still unread, oldest first."""
        return [image for slot, image in self.pictures.items()
                if slot in self.stacks and not self.stacks[slot].read]

    def recount(self, read: Callable[[Frame], int | None]) -> list[tuple[str, int, int]]:
        """Second read of named stacks with no count, from their pictures; returns (name, stars, count) resolved."""
        resolved = []
        for slot, stack in sorted(self.stacks.items()):
            if stack.conflict or stack.name is None or stack.count is not None:
                continue
            image = self.pictures.get(slot)
            value = read(image) if image is not None else None
            if value is not None:
                stack.count = value
                resolved.append((stack.name, stack.stars, value))
        return resolved

    def items(self, materials: MaterialIndex) -> tuple[dict[str, list[int]], list[dict[str, object]], list[str]]:
        """(material id → counts per star (1★, 2★, 3★) or one count without stars, stacks left
        unread for the record, names without a material id).

        An ingredient with stars on any of its stacks keeps a count per star; a stack of it
        whose stars were not seen cannot go to a level, so it stays unread."""
        read: dict[str, list[Stack]] = {}
        unresolved: list[dict[str, object]] = []
        unknown: list[str] = []
        for _slot, stack in sorted(self.stacks.items()):
            material = None if stack.name is None or stack.conflict else materials.material_id(stack.name, stack.rank)
            entry: dict[str, object] = {"rank": stack.rank, "stars": min(stack.stars, 3),
                                        "count": None if stack.conflict else stack.count}
            if material is None:
                if stack.name is not None and not stack.conflict:
                    unknown.append(stack.name)
                    entry["name"] = stack.name
                unresolved.append(entry)
            elif stack.count is None:
                unresolved.append({**entry, "material": str(material)})
            else:
                read.setdefault(str(material), []).append(stack)
        items: dict[str, list[int]] = {}
        for key, stacks in read.items():
            if not any(stack.stars for stack in stacks):
                items[key] = [sum(stack.count or 0 for stack in stacks)]
                continue
            counts = [0, 0, 0]
            for stack in stacks:
                if stack.stars:
                    counts[min(stack.stars, 3) - 1] += stack.count or 0
                else:
                    unresolved.append({"rank": stack.rank, "stars": 0, "count": stack.count, "material": key})
            items[key] = counts
        unresolved += [{"rank": None, "stars": 0, "count": None} for _ in self.gaps()]
        return items, unresolved, unknown


class FailurePictures:
    """Saves the pictures of unread stacks under debug/cooking_inventory_scan/<run>/ for the log."""

    def __init__(self, root: Path | None = None):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.relative = Path("debug") / "cooking_inventory_scan" / stamp
        self.folder = (root or data_directory(app_root())) / self.relative
        self.saved = 0

    def __call__(self, page: int, failure: Failure) -> str | None:
        if failure.image is None or self.saved >= MAX_PICTURES:
            return None
        self.saved += 1
        name = f"p{page:02d}-{failure.kind}-{self.saved:02d}.png"
        try:
            save_image(self.folder / name, failure.image, full_frame=False)  # crops of the list: no UID
        except (OSError, ValueError, cv2.error):
            return None
        return (self.relative / name).as_posix()


def explain_gaps(gaps: Iterable[tuple[int, int]], spans: Mapping[int, tuple[int, int]]) -> list[str]:
    """One log line per list row with slots no page found a stack in, saying which pages' range
    of recognised rows takes that row in (``spans``: page → first and last row of its stacks; a
    whole first or last row a page missed is outside its range). In a page's range: its ring was
    not found there. In none: the rows between two pages were likely miscounted, or a page missed
    its first or last row whole."""
    lines = []
    by_row: dict[int, list[int]] = {}
    for row, column in gaps:
        by_row.setdefault(row, []).append(column + 1)
    for row, columns in sorted(by_row.items()):
        where = f"第 {row + 1} 行第 {'、'.join(map(str, sorted(columns)))} 格没有找到格子"
        pages = sorted(page for page, (low, high) in spans.items() if low <= row <= high)
        if pages:
            lines.append(f"{where}：第 {'、'.join(map(str, pages))} 屏认出的行范围包括这一行，可能是格子的外圈没认出来。")
        else:
            lines.append(f"{where}：没有哪一屏认出的行范围包括这一行，可能是翻页时行数算错了，也可能是某一屏首尾整行都没认出来。")
    return lines


def _progress(tally: InventoryTally, page: int | None = None,
              t: CookingText = CookingText()) -> str:
    head = t("扫描料理库存") + " · " + (t("第 {n} 屏", n=page) if page else t("完成"))
    text = f"{head}\n{t('已识别 {n} 格', n=tally.named)} · {t('未识别 {n} 格', n=tally.failed)}"
    if tally.failed:
        text += "\n" + t("下面是没认出的格子：")
    return text


@dataclass(frozen=True)
class InventoryScan:
    """What a walk through the list found: every stack that it saw is in ``items`` or in ``unresolved``."""

    items: dict[str, list[int]]
    unresolved: list[dict[str, object]]  # stacks seen but not fully read
    warnings: list[str]


def scan_inventory(macros: IngredientListMacros, report: InventoryReport, show: Callable[..., None], materials: MaterialIndex,
                   missing: Callable[[str], Collection[int]] = not_collected,
                   save: Callable[[int, Failure], str | None] | None = None,
                   t: CookingText = CookingText()) -> Covered[InventoryScan]:
    """Run the plan, report what it read, and return it. ``missing``: what an account surely does not have. Raises ``MacroFailed``."""
    show(t("扫描料理库存") + " · " + t("进入自由烹饪"))
    macros.enter_free_cooking()
    whose = report.settle_account(macros.task, unread="opened")

    def read_list() -> Covered[InventoryScan]:
        ruled_out = missing(whose.key)
        whose.went_by_record = bool(ruled_out)
        return _read_list(macros, show, materials, ruled_out, save, t)

    covered = read_list()
    if whose.was_another():
        macros.task.log("读到了游戏右下角的 UID，不是开始时认的那个账号，库存按这个账号重新读一遍。")
        covered = read_list()
    if isinstance(covered, Part) and not (covered.seen.items or covered.seen.unresolved):
        raise MacroFailed(f"没有读到任何格子：{covered.missing}")
    report.confirm_account()
    report.read(covered)
    return covered


def _read_list(macros: IngredientListMacros, show: Callable[..., None], materials: MaterialIndex, ruled_out: Collection[int],
               save: Callable[[int, Failure], str | None] | None, t: CookingText) -> Covered[InventoryScan]:
    """Read the whole list. ``ruled_out``: what the account surely does not have."""
    # Unnamed icons get a second look among this account's possible ingredients.
    macros.expect_ingredients(materials.candidates(without=ruled_out))
    show(t("扫描料理库存") + " · " + t("切换到「全部」"))
    macros.open_all_category()
    tally = InventoryTally()
    walk = macros.inventory_pages(materials.candidates())
    spans: dict[int, tuple[int, int]] = {}  # page → first and last row of the stacks it showed
    for reading in walk:
        rows = [row for row, _ in reading.slots]
        if rows:
            spans[reading.page] = (min(rows), max(rows))
        for failure in tally.add(reading):
            path = save(reading.page, failure) if save else None
            macros.task.log(f"第 {reading.page} 屏：{failure.label}" + (f"，截图：{path}" if path else "") + "。")
        show(_progress(tally, reading.page, t), tally.open_pictures())
    for name, stars, value in tally.recount(macros.read_count):
        stars_text = f"（{_stars(stars)}）" if stars else ""
        macros.task.log(f"按这次扫描读到的数字形状补读：{name}{stars_text}的数量为 {value}。")
    show(_progress(tally, t=t), tally.open_pictures())
    for line in explain_gaps(tally.gaps(), spans):
        macros.task.log(line)
    items, unresolved, unknown = tally.items(materials)
    return walk.of(InventoryScan(items, unresolved, _warnings(tally, unknown)))


def _warnings(tally: InventoryTally, unknown: Iterable[str]) -> list[str]:
    warnings = []
    if tally.unnamed:
        warnings.append(f"{tally.unnamed} 格食材图标没认出，记为未知")
    if tally.uncounted:
        warnings.append(f"{tally.uncounted} 格数量没读清，记为未知")
    if tally.conflicts:
        warnings.append(f"{tally.conflicts} 格在相邻两屏读到的内容不同，记为未知")
    gaps = len(tally.gaps())
    if gaps:
        warnings.append(f"{gaps} 个位置没有找到格子，记为未知")
    unknown = sorted(set(unknown))
    if unknown:
        warnings.append("没有对应编号的食材（记为未知）：" + "、".join(unknown))
    return warnings


def _summary(covered: Covered[InventoryScan], account: str, pictures: FailurePictures, t: CookingText) -> tuple[str, str]:
    """How it went, for the log and for the window beside the game."""
    scan, missing = (covered.all, None) if isinstance(covered, Whole) else (covered.seen, covered.missing)
    if missing is None:
        summary = f"库存扫描完成：{len(scan.items)} 种食材，接着存进{account}的料理记录。"
    else:
        summary = (f"库存扫描只覆盖了列表的一部分：看到 {len(scan.items)} 种食材，"
                   f"没看到的保留上次的数量并标为未覆盖，接着存进{account}的料理记录。")
    warnings = [*([] if missing is None else [f"没有覆盖整个列表：{missing}"]), *scan.warnings,
                *([f"没认出的格子截图在 {pictures.relative.as_posix()}"] if pictures.saved else [])]
    shown = t(account) + " · " + t("inventoryRead" if missing is None else "inventoryPartial", n=len(scan.items)) if t.words else summary
    return summary + ("" if not warnings else "注意：" + "；".join(warnings) + "。"), shown if missing is None else f"{shown}\n{t.detail(missing)}"


def inventory_scan_task(macros: IngredientListMacros, params: Mapping[str, Any]) -> bool:
    """The task ``obsyc.next.cooking_inventory_scan`` (registered in ``cooking.wiring``). There is nothing to choose for it."""
    try:
        session = read_session(params, LABEL)
        refuse_unknown(params, ("session",))
    except ValueError as error:
        macros.task.log(f"{LABEL}未开始：{error}")
        return False
    t, report, pictures = CookingText.load(), InventoryReport(session), FailurePictures()

    def scan() -> str:
        with macros.task.overlay() as show:
            try:
                found = scan_inventory(macros, report, show, MaterialIndex.load(), save=pictures, t=t)
            except MacroFailed as error:
                show(f"{t('库存扫描未完成')}\n{t.detail(str(error))}")
                raise
            said, shown = _summary(found, account_text(report.account), pictures, t)
            macros.task.log(said)
            show(shown)
            return said

    return run_task(macros.task, report, scan)
