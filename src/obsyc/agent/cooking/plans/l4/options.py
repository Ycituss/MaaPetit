"""The task's options, read once before anything is done in the game: the values they are saved as,
and the settings a whole run keeps to.

A count left out takes the default; an explicit 0 keeps its meaning (cook until the ingredients
run out, or only unlock). A value that is there but wrong, such as a negative or non-integer
count, is an error: the task must not run with it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from obsyc.agent import runtime_paths
from obsyc.agent.cooking.plans.l4.limits import Limits
from obsyc.agent.cooking.stock.units import QUALITIES
from obsyc.agent.cooking.stove.l3.cook import CookRules
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.cooking.vision import DEFAULT_COOK_MAX_QUALITY, normalize_cook_max_quality
from obsyc.agent.layers.l4.task_params import refuse_unknown
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root

DEFAULT_SCREENSHOT_DIR = Path("screenshots/cooking/miracle_feast")
MAX_PORTIONS = 999
MAX_LINES = 20  # said of what the options could not be read as
UNREADABLE = object()
# Every name in what the task is started with, by its options and by the workbench. They are read below, in ``reserve``
# and in ``plan``, all of them by way of ``auto_cook.asked_for``.
PARAMS = ("plan", "explore", "reserve", "max_quality", "max_stars", "max_portions", "max_rounds", "auto_max_batch",
          "stop_when_daily_full", "auto_miracle_feast_screenshot", "miracle_feast_screenshot_dir",
          "miracle_feast_screenshot_mask_uid")


class OptionError(ValueError):
    """A value that is there but wrong. The text names it, for the user."""


class RequestRefused(Exception):
    """What the options ask for cannot be cooked as it is meant, so nothing is. ``lines`` say why, for
    the user."""

    def __init__(self, *lines: str):
        super().__init__(*lines)
        self.lines = lines


@dataclass
class Findings:
    """What reading the options came across, user-facing. ``check`` comes after the last of them."""

    errors: list[str] = field(default_factory=list)  # values that are there but wrong
    notes: list[str] = field(default_factory=list)  # what was left out

    def check(self) -> None:
        """Refuse a request with errors (``RequestRefused``) before anything is done in the game: a
        wrong count or star level could cook more than meant."""
        if self.errors:
            raise RequestRefused(*self.errors[:MAX_LINES],
                                 "任务选项里有不合法的数量或星级，没有做菜。请在任务选项里改正后重新运行。")


def check_names(params: Mapping[str, Any]) -> None:
    """Raises ``RequestRefused`` when something was set that this version cannot tell."""
    try:
        refuse_unknown(params, PARAMS)
    except ValueError as error:
        raise RequestRefused(f"任务选项里{error}没有做菜。") from error


def option_value(raw: Any) -> Any:
    """The task option's value: JSON text of the list or mapping the workbench sends, parsed so
    both launchers take the same path. Text that does not start like JSON (``[`` or ``{``) is the
    plain text format and comes back as it is; JSON that does not parse is ``UNREADABLE``."""
    if isinstance(raw, str) and raw.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(raw)
        except ValueError:
            return UNREADABLE
    return raw


def read_count(value: Any) -> int | None:
    """A whole number of 0 or more (an int, or text of digits), else None. Bools are not counts."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value >= 0 else None
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return None


def read_portions(value: Any, default: int) -> int | None:
    """Portions to cook: ``default`` when left out, else 0 to ``MAX_PORTIONS`` (0 = until the
    ingredients run out, or only unlock). None for a value that is there but not a count."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    portions = read_count(value)
    return None if portions is None else min(MAX_PORTIONS, portions)


def _read_stars(value: Any) -> int:
    """Highest star level of chosen ingredients to use, 1 to 3; anything else means no limit."""
    try:
        stars = int(value)
    except (TypeError, ValueError):
        return 3
    return stars if 1 <= stars <= 3 else 3


@dataclass(frozen=True)
class Settings:
    """What a whole run keeps to."""

    rules: CookRules = CookRules()  # what the stove cooks every dish by
    max_portions: int = 0  # of the selected dish, and of a dish of the plan without a count
    max_rounds: int = 0  # rounds of the selected dish, however many portions each makes; 0 means no limit
    limits: Limits = Limits()  # what may be used of each ingredient
    text: CookingText = field(default_factory=CookingText, compare=False, repr=False)


def settings_from(params: Mapping[str, Any], errors: list[str] | None = None) -> Settings:
    """The task's settings, but for what is kept back (``reserve.read_settings`` gives them with it). A
    count of portions or rounds that is there but not a whole number of 0 or more, or too many
    portions, is named in ``errors`` (and taken as 0 when the caller does not ask)."""
    errors = errors if errors is not None else []
    portions, rounds = params.get("max_portions"), params.get("max_rounds")
    if (read_count(portions) or 0) > MAX_PORTIONS:
        # Not taken as the most there may be: a scheduled run has no form that checks it first.
        errors.append(f"份数「{portions}」超过了 {MAX_PORTIONS}")
    max_portions, max_rounds = read_portions(portions, 0), read_portions(rounds, 0)
    if max_portions is None:
        errors.append(f"份数「{portions}」不是 0 或正整数")
    if max_rounds is None:
        errors.append(f"轮数「{rounds}」不是 0 或正整数")
    rules = CookRules(
        auto_max=params.get("auto_max_batch") is not False,
        stop_when_daily_full=params.get("stop_when_daily_full") is True,
        screenshots=_screenshot_folder(params),
        mask_uid=params.get("miracle_feast_screenshot_mask_uid") is not False,
    )
    quality = normalize_cook_max_quality(params.get("max_quality", DEFAULT_COOK_MAX_QUALITY))
    return Settings(rules, max_portions or 0, max_rounds or 0,
                    Limits(max_rank=QUALITIES.index(quality), max_stars=_read_stars(params.get("max_stars"))))


def _screenshot_folder(params: Mapping[str, Any]) -> Path | None:
    """Where pictures of a 奇迹盛宴 go; None to keep none, or when the folder makes no sense."""
    if params.get("auto_miracle_feast_screenshot") is not True:
        return None
    raw = params.get("miracle_feast_screenshot_dir")
    configured = raw.strip() if isinstance(raw, str) else ""
    try:
        directory = Path(configured).expanduser() if configured else DEFAULT_SCREENSHOT_DIR
        return directory if directory.is_absolute() else runtime_paths.data_directory(app_root()) / directory
    except TaskStopped:
        raise
    except (ValueError, RuntimeError):
        return None
