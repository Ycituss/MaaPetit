from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.neighbors.l2.faces import FaceRow
from tests import test_neighbor_scan as stars
from tests.drawn_lists import Drawn

LIST = "FaceRow"
PROOF = {"neighbors/l2/faces.py sign PROOF": "nobody's portrait shows in the last place in sight, not even its left half. The last of more "
                                             "faces than fit comes to rest where no place after it is in sight"}


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    game = stars.Stars([stars.Person(f"友{number}") for number in range(14 if long else 4)], where="profile", view=view)
    return Drawn(FaceRow(RuntimeOps(game)), lambda: game.faces_at, lambda at: setattr(game, "faces_at", at), game._end(), rows=len(game.people))
