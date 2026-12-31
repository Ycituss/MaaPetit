"""What ``paging.push`` promises to every list: one move, and how far it is as far as anybody knows."""

import numpy as np
import pytest

from obsyc.agent.layers.l1 import NOT_SENT, STALE, Command, Observation, Sent
from obsyc.agent.layers.l2.closed_loop import STALE_LOOKS, DetectionFailed
from obsyc.agent.layers.l2.paging import Move, NotSent, Way, push

SENT, UNCERTAIN = Command(Sent.SENT), Command(Sent.UNCERTAIN)
DRAG, WHEEL = Move.about(275, 30), Move.about(130, 60)


class Game:
    """What a move is answered with is the next of ``answers``."""

    def __init__(self, *answers):
        self.answers, self.aimed, self.waited = list(answers), [], 0.0

    def observe(self):
        return Observation(np.zeros((720, 1280, 3), np.uint8))

    def wait(self, seconds):
        self.waited += seconds

    def way(self, move):
        def send(seen):
            self.aimed.append((move, seen))
            return self.answers.pop(0)
        return Way(send, move)


def pushed(game, *moves):
    return push(game, game.observe(), [game.way(move) for move in moves or (DRAG, WHEEL)], action="翻页")


def test_one_move_goes_out_and_nothing_is_sent_after_it():
    game = Game(SENT)
    assert pushed(game) == DRAG and len(game.aimed) == 1


def test_the_next_way_is_tried_only_when_nothing_went_out():
    game = Game(NOT_SENT, SENT)
    assert pushed(game) == WHEEL and game.waited > 0
    assert game.aimed[0][1] is not game.aimed[1][1]


@pytest.mark.parametrize("answer", [UNCERTAIN, Command(Sent.SENT, focus_lost=True)])
def test_a_move_that_may_not_have_been_made_says_so(answer):
    """A list that stands still after it says nothing, and one that moved may have gone any part of the way."""
    game = Game(answer)
    move = pushed(game)
    assert len(game.aimed) == 1  # nothing else before somebody looked
    assert not move.sure and move.allows(0) and move.allows(140) and move.allows(300) and not move.allows(320)
    assert not move.cut_short(5) and pushed(Game(SENT)).cut_short(5)


def test_a_refused_move_is_aimed_again_from_a_new_picture():
    game = Game(STALE, SENT)
    assert pushed(game, DRAG) == DRAG
    assert game.aimed[0][1] is not game.aimed[1][1]


def test_the_player_reads_why_when_no_way_goes_out():
    with pytest.raises(NotSent, match="翻页失败"):
        pushed(Game(NOT_SENT, NOT_SENT))
    with pytest.raises(DetectionFailed, match="过期") as refused:
        pushed(Game(*[STALE] * (STALE_LOOKS + 1)))
    assert not isinstance(refused.value, NotSent)  # another way would be refused as well
