from obsyc.agent.crafting.l2.crafting import CraftPages, CraftTableVision
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from tests import test_craft_queue as tables
from tests.drawn_lists import Drawn

LIST = "CraftPages"
PROOF = {"crafting/l2/crafting.py room_below": "bare paper where the cards of the next row would begin",
         "crafting/l2/crafting.py sign PROOF": "none of its own: room_below"}


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    table = tables.Table({}, names=tables.NAMES[:48 if long else 5], view=view)
    pages = CraftPages(CraftTableVision(RuntimeOps(table), tables.NAMES))
    return Drawn(pages, lambda: table.y, lambda y: setattr(table, "y", y), table.end(), rows=8 if long else 1)
