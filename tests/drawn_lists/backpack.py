from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.shared.l2.backpack_panel import BackpackPanel
from tests import test_backpack_scan as bags
from tests.drawn_lists import Drawn

LIST = "BackpackPanel"
PROOF = {"shared/l2/backpack_panel.py room_below": "bare panel where the discs of the next row would begin"}


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    game = bags.Bag({"家具": [(seed, 1) for seed in range(90 if long else 5)]}, page="bag", view=view)
    game.tab = "家具"
    return Drawn(BackpackPanel(RuntimeOps(game)), lambda: game.y, lambda y: setattr(game, "y", y), game._end(),
                 rows=23 if long else 2)
