"""Deterministic planning & fail-closed validation for Glenn's Goods daily fish auto-selection.

Pure Python module with zero UI/OpenCV dependencies. Evaluates each inspected inventory
slot against today's fishing record (`TodayFishingRecord`) and user options, producing
either `SELECT(target_qty)` or `SKIP(reason)`.

Safety invariant (MVP): `auto_confirm_sell` is hard-locked to `False` so the automation
never clicks the final "出售物品" sell confirmation button.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from obsyc.agent.fish_rarity import ALL_KNOWN_FISH_NAMES, normalize_fish_lookup_name
from obsyc.agent.fishing_record import TodayFishingRecord

VALID_STAR_RATINGS = frozenset((1, 2, 3))
_AQUATIC_CATEGORY_KEYWORDS = ("水生生物", "水生", "aquatic")


class QuotaMode(StrEnum):
    """How today's caught counts cap the number of fish selected in Glenn's Goods."""

    TODAY_QUOTA = "today_quota"
    UNLIMITED = "unlimited"
    ALL_SPECIES = "all_species"


class SkipReason(StrEnum):
    """Structured reason explaining why a slot was skipped or deselected (Fail-Closed)."""

    ALREADY_SELECTED = "already_selected"
    UNDONATED = "undonated"
    RADIANT = "radiant"
    NOT_AQUATIC = "not_aquatic"
    UNKNOWN_SPECIES = "unknown_species"
    INVALID_STARS = "invalid_stars"
    STOCK_MISMATCH = "stock_mismatch"
    LOW_CONFIDENCE = "low_confidence"
    NOT_CAUGHT_TODAY = "not_caught_today"
    RESERVE_LIMIT = "reserve_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    QUANTITY_VERIFY_FAILED = "quantity_verify_failed"
    DESELECT_FAILED = "deselect_failed"


SKIP_REASON_ZH: dict[SkipReason, str] = {
    SkipReason.ALREADY_SELECTED: "已选中",
    SkipReason.UNDONATED: "未捐赠",
    SkipReason.RADIANT: "焕彩个体",
    SkipReason.NOT_AQUATIC: "非水生生物",
    SkipReason.UNKNOWN_SPECIES: "未匹配鱼类词典",
    SkipReason.INVALID_STARS: "星级识别失败",
    SkipReason.STOCK_MISMATCH: "持有数双源校验不一致",
    SkipReason.LOW_CONFIDENCE: "识别置信度不足",
    SkipReason.NOT_CAUGHT_TODAY: "非今日钓获",
    SkipReason.RESERVE_LIMIT: "留存数量保护",
    SkipReason.QUOTA_EXHAUSTED: "今日配额已满",
    SkipReason.QUANTITY_VERIFY_FAILED: "调数复核失败(已撤销)",
    SkipReason.DESELECT_FAILED: "取消选中失败(已中止)",
}


@dataclass(frozen=True)
class GlennSellConfig:
    """User-configurable options for Glenn's Goods daily fish auto-selection."""

    quota_mode: QuotaMode = QuotaMode.TODAY_QUOTA
    exclude_undonated: bool = True
    exclude_radiant: bool = True
    reserve_count: int = 1
    auto_confirm_sell: bool = False

    def __post_init__(self) -> None:
        if self.auto_confirm_sell:
            raise ValueError("MVP 硬锁定 auto_confirm_sell=False，禁止自动点击最终出售按钮。")
        if self.reserve_count < 0:
            raise ValueError(f"reserve_count 不能为负数：{self.reserve_count}")

    @property
    def effective_reserve_count(self) -> int:
        """Minimum per-slot reserve enforced during planning.

        In `ALL_SPECIES` clearance mode, every inventory slot is hard-guaranteed to keep
        at least 1 fish even if `reserve_count` was configured as 0.
        """
        if self.quota_mode == QuotaMode.ALL_SPECIES:
            return max(1, self.reserve_count)
        return self.reserve_count

    @classmethod
    def from_params(cls, params: dict[str, object] | None) -> GlennSellConfig:
        raw = params if isinstance(params, dict) else {}
        mode_raw = str(raw.get("quota_mode") or QuotaMode.TODAY_QUOTA.value).strip().lower()
        if mode_raw == QuotaMode.UNLIMITED.value:
            quota_mode = QuotaMode.UNLIMITED
        elif mode_raw == QuotaMode.ALL_SPECIES.value:
            quota_mode = QuotaMode.ALL_SPECIES
        else:
            quota_mode = QuotaMode.TODAY_QUOTA
        exclude_undonated = bool(raw.get("exclude_undonated", True))
        exclude_radiant = bool(raw.get("exclude_radiant", True))
        reserve_raw = raw.get("reserve_count", 1)
        if reserve_raw in (None, ""):
            reserve_count = 1
        elif isinstance(reserve_raw, (int, float)):
            reserve_count = max(0, int(reserve_raw))
        else:
            try:
                reserve_count = max(0, int(str(reserve_raw).strip()))
            except ValueError:
                reserve_count = 1
        return cls(
            quota_mode=quota_mode,
            exclude_undonated=exclude_undonated,
            exclude_radiant=exclude_radiant,
            reserve_count=reserve_count,
            auto_confirm_sell=False,
        )


def is_aquatic_category(category: str | None) -> bool:
    """Return True iff the detail bubble subtitle indicates an aquatic creature (`水生生物`)."""
    cleaned = "".join(str(category or "").split()).casefold()
    if not cleaned:
        return False
    return any(kw in cleaned for kw in _AQUATIC_CATEGORY_KEYWORDS)


def canonicalize_known_fish(name: str | None) -> str | None:
    """Normalize OCR fish name and return it only if present in `ALL_KNOWN_FISH_NAMES`."""
    norm = normalize_fish_lookup_name(name)
    if norm and norm in ALL_KNOWN_FISH_NAMES:
        return norm
    return None


def reconcile_stock_count(
    tile_stock: int | None,
    bubble_stock: int | None,
) -> tuple[int | None, bool]:
    """Dual-source stock count verification between grid tile and detail bubble.

    - `bubble_stock` (from the detail bubble when first clicked, defaulting to full stack)
      must be a positive integer (`>= 1`).
    - When `tile_stock` is also observed (`>= 1`), both sources must agree exactly;
      any discrepancy fails closed (`(None, False)`).
    - When `tile_stock` is `None` (not pre-read due to visual occlusion), `bubble_stock`
      is accepted as the verified stock count.
    """
    if bubble_stock is None or not isinstance(bubble_stock, int) or bubble_stock < 1:
        return (None, False)
    if tile_stock is not None:
        if not isinstance(tile_stock, int) or tile_stock < 1:
            return (None, False)
        if tile_stock != bubble_stock:
            return (None, False)
    return (bubble_stock, True)


@dataclass(frozen=True)
class SlotObservation:
    """Structured inspection result for one inventory slot."""

    name: str | None
    category: str | None
    stars: int | None
    stock: int | None
    is_undonated: bool = False
    is_radiant: bool = False
    confidence_ok: bool = True
    tile_stock: int | None = None


@dataclass(frozen=True)
class SlotDecision:
    """Deterministic action returned by `GlennSellPlanner.evaluate`."""

    action: Literal["SELECT", "SKIP"]
    target_qty: int = 0
    reason: SkipReason | None = None
    canonical_name: str | None = None
    stars: int | None = None
    stock: int | None = None


@dataclass(frozen=True)
class GlennSellSummary:
    """Aggregated execution statistics for structured logging and verification."""

    day_key: str
    account_key: str
    quota_mode: QuotaMode
    selected_slots: int
    selected_total_qty: int
    selected_by_species_star: dict[tuple[str, int], int]
    skip_counts: dict[SkipReason, int]
    remaining_quota: dict[str, int]

    def format_zh(self) -> str:
        parts = [
            f"格连自动勾选完成（日期 {self.day_key}，模式 {self.quota_mode.value}，未点击出售按钮）",
            f"已勾选 {self.selected_slots} 格共 {self.selected_total_qty} 条",
        ]
        if self.selected_by_species_star:
            items = ", ".join(
                f"{name}({stars}★)x{qty}"
                for (name, stars), qty in sorted(self.selected_by_species_star.items())
            )
            parts.append(f"勾选明细：{items}")
        if self.skip_counts:
            skips = ", ".join(
                f"{SKIP_REASON_ZH.get(reason, reason.value)}={cnt}"
                for reason, cnt in sorted(self.skip_counts.items(), key=lambda kv: kv[0].value)
            )
            parts.append(f"跳过统计：{skips}")
        leftover = {k: v for k, v in self.remaining_quota.items() if v > 0}
        if self.quota_mode == QuotaMode.TODAY_QUOTA and leftover:
            rem_text = ", ".join(f"{k}x{v}" for k, v in sorted(leftover.items()))
            parts.append(f"剩余未匹配配额：{rem_text}")
        preselected = self.skip_counts.get(SkipReason.ALREADY_SELECTED, 0)
        if self.quota_mode == QuotaMode.TODAY_QUOTA and preselected > 0:
            parts.append(
                f"注意：发现 {preselected} 格在启动前已手动预选（未计入今日配额扣减），出售前请人工核对总数"
            )
        return " | ".join(parts)


class GlennSellPlanner:
    """Stateful quota & reservation planner for a single Glenn's Goods selection run.

    `evaluate()` is pure (does not mutate quota) so the caller can first adjust the UI
    quantity and verify OCR == `target_qty` before calling `commit_selection()`. If UI
    adjustment fails, call `record_skip(SkipReason.QUANTITY_VERIFY_FAILED)` instead so
    quota is never leaked.
    """

    def __init__(
        self,
        record: TodayFishingRecord,
        config: GlennSellConfig | None = None,
    ) -> None:
        self.record = record
        self.config = config if config is not None else GlennSellConfig()
        self.initial_quota: dict[str, int] = {}
        for raw_name, qty in record.sellable_fish():
            canon = canonicalize_known_fish(raw_name) or raw_name.strip()
            if canon:
                self.initial_quota[canon] = self.initial_quota.get(canon, 0) + int(qty)
        self.remaining_quota: dict[str, int] = dict(self.initial_quota)
        self.selected_slots: int = 0
        self.selected_total_qty: int = 0
        self.selected_by_species_star: Counter[tuple[str, int]] = Counter()
        self.skip_counts: Counter[SkipReason] = Counter()

    @property
    def has_pending_work(self) -> bool:
        if self.config.quota_mode == QuotaMode.ALL_SPECIES:
            return True
        if not self.initial_quota:
            return False
        if self.config.quota_mode == QuotaMode.UNLIMITED:
            return True
        return any(qty > 0 for qty in self.remaining_quota.values())

    def evaluate(self, obs: SlotObservation) -> SlotDecision:
        """Evaluate one slot under strict fail-closed rules without mutating planner state."""
        if not obs.confidence_ok:
            return SlotDecision(action="SKIP", reason=SkipReason.LOW_CONFIDENCE)
        if not is_aquatic_category(obs.category):
            return SlotDecision(action="SKIP", reason=SkipReason.NOT_AQUATIC)

        canonical = canonicalize_known_fish(obs.name)
        if canonical is None:
            return SlotDecision(action="SKIP", reason=SkipReason.UNKNOWN_SPECIES)

        if obs.stars not in VALID_STAR_RATINGS:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.INVALID_STARS,
                canonical_name=canonical,
            )

        stock, stock_ok = reconcile_stock_count(obs.tile_stock, obs.stock)
        if not stock_ok or stock is None:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.STOCK_MISMATCH,
                canonical_name=canonical,
                stars=obs.stars,
            )

        if self.config.exclude_undonated and obs.is_undonated:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.UNDONATED,
                canonical_name=canonical,
                stars=obs.stars,
                stock=stock,
            )

        if self.config.exclude_radiant and obs.is_radiant:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.RADIANT,
                canonical_name=canonical,
                stars=obs.stars,
                stock=stock,
            )

        if self.config.quota_mode != QuotaMode.ALL_SPECIES and self.initial_quota.get(canonical, 0) <= 0:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.NOT_CAUGHT_TODAY,
                canonical_name=canonical,
                stars=obs.stars,
                stock=stock,
            )

        # Hard invariant: `effective_reserve_count` is enforced independently per inventory slot
        # (never pooled across slots). Even when the same (species, stars) occupies
        # multiple slots (e.g. a normal stack and an unlabelled radiant stack), every
        # slot retains at least `effective_reserve_count` fish and is never emptied.
        sellable = stock - self.config.effective_reserve_count
        if sellable <= 0:
            return SlotDecision(
                action="SKIP",
                reason=SkipReason.RESERVE_LIMIT,
                canonical_name=canonical,
                stars=obs.stars,
                stock=stock,
            )

        if self.config.quota_mode == QuotaMode.TODAY_QUOTA:
            rem = self.remaining_quota.get(canonical, 0)
            if rem <= 0:
                return SlotDecision(
                    action="SKIP",
                    reason=SkipReason.QUOTA_EXHAUSTED,
                    canonical_name=canonical,
                    stars=obs.stars,
                    stock=stock,
                )
            target_qty = min(sellable, rem)
        else:
            target_qty = sellable

        return SlotDecision(
            action="SELECT",
            target_qty=target_qty,
            canonical_name=canonical,
            stars=obs.stars,
            stock=stock,
        )

    def commit_selection(self, decision: SlotDecision) -> None:
        """Record a verified UI selection and decrement remaining quota."""
        if decision.action != "SELECT" or decision.target_qty <= 0 or not decision.canonical_name:
            return
        stars = decision.stars if decision.stars in VALID_STAR_RATINGS else 0
        self.selected_slots += 1
        self.selected_total_qty += decision.target_qty
        self.selected_by_species_star[(decision.canonical_name, stars)] += decision.target_qty
        if self.config.quota_mode == QuotaMode.TODAY_QUOTA:
            rem = self.remaining_quota.get(decision.canonical_name, 0)
            self.remaining_quota[decision.canonical_name] = max(0, rem - decision.target_qty)

    def note_preselected_quota(self, species_name: str | None, qty: int) -> None:
        """Deduct a known pre-selected quantity from `remaining_quota` in `TODAY_QUOTA` mode."""
        if self.config.quota_mode != QuotaMode.TODAY_QUOTA or qty <= 0:
            return
        canon = canonicalize_known_fish(species_name) or str(species_name or "").strip()
        if canon and canon in self.remaining_quota:
            self.remaining_quota[canon] = max(0, self.remaining_quota[canon] - int(qty))

    def record_skip(self, reason: SkipReason) -> None:
        """Record a skipped slot reason for summary reporting."""
        self.skip_counts[reason] += 1

    def evaluate_and_commit(self, obs: SlotObservation) -> SlotDecision:
        """Convenience helper for offline simulations: evaluate and immediately commit or record skip."""
        decision = self.evaluate(obs)
        if decision.action == "SELECT":
            self.commit_selection(decision)
        elif decision.reason is not None:
            self.record_skip(decision.reason)
        return decision

    def summary(self) -> GlennSellSummary:
        return GlennSellSummary(
            day_key=self.record.day_key,
            account_key=self.record.account_key,
            quota_mode=self.config.quota_mode,
            selected_slots=self.selected_slots,
            selected_total_qty=self.selected_total_qty,
            selected_by_species_star=dict(self.selected_by_species_star),
            skip_counts=dict(self.skip_counts),
            remaining_quota=dict(self.remaining_quota),
        )
