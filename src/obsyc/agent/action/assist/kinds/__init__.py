"""The kinds of help, in the order in which they get to see a picture.

                                                       seconds to the next look: in front, behind other windows, after it acted
Fertilizer      notes when the player starts a batch        0.35    -       0.35
Rhythm          plays a song on the Alai Stage              0.1     0.4     2
Dialogue        goes on with dialogues                      0.2     0.5     0.14    much sooner while one goes on
Sprint          runs while the player walks                 0.2     -       1.8
Eating          eats when no strength is left               0.6     -       4.2     as ``stamina`` says
Fishing         reels in when a fish bites                  0.1     0.4     0.8
HarvestStats    counts what is caught                       0.25    -       0.25
GiftStand       sends a friendship surprise box            0.25    -       0.55    5 after clicking Send
Pickup          picks up what the player chose              0.2     -       0.24
Jump            jumps over what is in the way               0.1     -       0.55
Tongs           uses the tongs on the shore                 0.1     -       0.75
BugNet          uses the bug net                            0.1     -       0.75
CookingScenes   skips the scenes after cooking              0.2     0.5     0.4     sooner once the player is at the stove
CraftingScenes  skips the scenes after crafting             0.2     0.5     0.4     sooner once he is at the workbench
Footprints      claims the rewards of the footprints        0.6     -       1.6
Album           claims the rewards of the album             0.6     -       1.6
ItemLabels      shows labels over the inventory             0.2     -       0.2     sooner while scrolling
FlowerPairs     includes labels and tracks flower stock     0.2     -       0.2     shares the same window

One more is a file beside this one, with a ``Help`` in it (``help.py`` says what that is), and three lines here: in the table
above, among the imports and in ``KINDS``.

A place in the order is meant where the line says why, with the commit that found out. The others stand in the order in which
they came, and may change places: that only decides which of two keys is pressed first when one picture asks for both. Whoever
is busy for a while says so, and nobody behind it gets to see the old picture.
"""
from __future__ import annotations

from obsyc.agent.action.assist.help import Help
from obsyc.agent.action.assist.kinds.claims import Album, Footprints
from obsyc.agent.action.assist.kinds.cutscenes import CookingScenes, CraftingScenes
from obsyc.agent.action.assist.kinds.dialogue import Dialogue
from obsyc.agent.action.assist.kinds.eating import Eating
from obsyc.agent.action.assist.kinds.fertilizer import Fertilizer
from obsyc.agent.action.assist.kinds.fishing import Fishing
from obsyc.agent.action.assist.kinds.harvest import HarvestStats
from obsyc.agent.action.assist.kinds.jump import Jump
from obsyc.agent.action.assist.kinds.labels import FlowerPairs, ItemLabels
from obsyc.agent.action.assist.kinds.pickup import Pickup
from obsyc.agent.action.assist.kinds.planet_gift import GiftStand
from obsyc.agent.action.assist.kinds.rhythm import Rhythm
from obsyc.agent.action.assist.kinds.sprint import Sprint
from obsyc.agent.action.assist.kinds.tools import BugNet, Tongs

KINDS: tuple[type[Help], ...] = (
    Fertilizer,     # first: a click counts for the batch on the picture, and that goes by the time (b009ae3d0)
    Rhythm,         # before all who may take their time: the first bar is timed by the picture (721d78d91)
    Dialogue,       # before all who ask ``assist.talk``: nothing is pressed into an open dialogue (88c75370e)
    Sprint,
    Eating,         # before all who ask ``assist.strength``: without strength a tool does nothing (57c3e623b)
    Fishing,        # before those who press or count something: the picture of a bite is its alone (2d4024c3f)
    HarvestStats,
    GiftStand,
    Pickup,
    Jump,
    Tongs,          # only one of these two clicks on a picture, the first that sees its prompt (50b1d1a33)
    BugNet,
    CookingScenes,
    CraftingScenes,
    Footprints,
    Album,
    ItemLabels,
    FlowerPairs,
)
