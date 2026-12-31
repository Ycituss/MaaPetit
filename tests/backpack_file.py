"""Puts a section into an account's backpack, as the host left it."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from obsyc.agent.shared.account_files import locked_files, now
from obsyc.agent.shared.backpack_record import INGREDIENTS, write_section


def put_stock(key: str, items: Mapping[str, Sequence[int]], *, root: Path | None = None, unresolved: Iterable[Mapping[str, object]] = (),
              whole: bool = True, carried: Mapping[str, Sequence[int]] | None = None) -> None:
    """The ingredients after a scan of the list at the stove (``keep_ingredients`` in ``obsyc-account/src/backpack.rs``): the counts, and the stacks that were
    ``unresolved``. ``carried``: the numbers from before of what a scan did not see that saw only a part of it (not ``whole``)."""
    at = now()
    more = {"unresolved": [*unresolved], "coverage": "" if whole else "partial", "carried": carried, "carried_at": at if carried else None}
    put_section(root, key, INGREDIENTS, {"items": items, "source": "scan", "updated_at": at, **{name: said for name, said in more.items() if said}}, at)


def put_section(root: Path | None, key: str, name: str, section: object, stamp: str) -> None:
    with locked_files("cuisine", root) as files:
        write_section(files, key, name, section, stamp)
