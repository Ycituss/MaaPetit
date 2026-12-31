from obsyc.agent.album.l2.album import AlbumList, AlbumVision
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from tests import test_album_scan as albums
from tests.drawn_lists import Drawn

LIST = "AlbumList"
PROOF = {"album/l2/album.py sign PROOF": "bare paper above the foot of the page, more of it than between two rows of 家具 or 服饰"}


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    section = albums.SECTIONS["clothing"]
    game = albums.Album({"clothing-tops": albums.items(80 if long else 5, {0})}, page="clothing-tops", view=view)
    ops = RuntimeOps(game)
    return Drawn(AlbumList(AlbumVision(ops), section, section.tabs[1], ops.observe(), 1), lambda: game.y, lambda y: setattr(game, "y", y),
                 max(0, len(game._list()) - game.size[1]), rows=14 if long else 1)
