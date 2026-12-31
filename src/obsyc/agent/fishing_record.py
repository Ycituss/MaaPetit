"""A single-account, single-game-day view of fishing data, independent of ledger I/O."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from obsyc.agent.fish_rarity import normalize_fish_lookup_name


def sanitize_fish_map(fish: object) -> dict[str, int]:
    cleaned: dict[str, int] = {}
    if not isinstance(fish, dict):
        return cleaned
    for raw_name, raw_qty in fish.items():
        name = str(raw_name or "").strip()
        if not name or len(name) > 24:
            continue
        qty = _count(raw_qty)
        if qty > 0:
            cleaned[name] = cleaned.get(name, 0) + qty
    return cleaned


def _species_counts(fish: dict[str, int]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for name, qty in fish.items():
        counts[normalize_fish_lookup_name(name)] += qty
    return counts


def _count(raw: object, default: int = 0) -> int:
    if not isinstance(raw, (int, float, str)) or isinstance(raw, bool):
        return default
    try:
        return max(0, int(raw))
    except (ValueError, OverflowError):
        return default


@dataclass(frozen=True)
class TodayFishingRecord:
    """Read-only snapshot of one game day's fishing statistics for a single account."""

    day_key: str
    account_key: str
    fish: dict[str, int]
    radiant_fish: dict[str, int]
    non_radiant_fish: dict[str, int]
    unidentified_catches: int
    session_count: int

    @classmethod
    def from_day(cls, account_key: str, day_key: str, day: object) -> TodayFishingRecord:
        if not isinstance(day, dict):
            return cls(day_key, account_key, {}, {}, {}, 0, 0)

        fish = sanitize_fish_map(day.get("fish"))
        sessions = day.get("sessions")
        entries = sessions if isinstance(sessions, list) else []
        # V1 ledgers can omit all or part of the day-level radiant breakdown.
        # Both sources describe the same catches. Deduct each species once,
        # even if the OCR name and the saved display name differ.
        daily = _species_counts(sanitize_fish_map(day.get("radiant_fish")))
        by_session: Counter[str] = Counter()
        for entry in entries:
            if isinstance(entry, dict):
                by_session.update(_species_counts(sanitize_fish_map(entry.get("radiant_fish"))))
        radiant = daily | by_session
        ordinary = _species_counts(fish) - radiant
        summary = day.get("summary")
        if not isinstance(summary, dict):
            summary = {}
        return cls(
            day_key=day_key,
            account_key=account_key,
            fish=fish,
            radiant_fish=dict(radiant),
            non_radiant_fish=dict(ordinary),
            unidentified_catches=_count(summary.get("unidentified_catches")),
            session_count=_count(summary.get("sessions"), len(entries)),
        )

    def sellable_fish(self) -> Iterator[tuple[str, int]]:
        """Return only positive, named ordinary catches eligible for a quota."""
        for name, count in self.non_radiant_fish.items():
            if name.strip() and count > 0:
                yield name, count

    @property
    def has_records(self) -> bool:
        return any(self.sellable_fish())

    @property
    def total_non_radiant(self) -> int:
        return sum(count for _, count in self.sellable_fish())
