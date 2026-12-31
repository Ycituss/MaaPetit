"""L2 for the scan of the backpack: the panel (``shared.l2.backpack_panel``), and the pictures kept of the cells that could not
be told."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Observation
from obsyc.agent.shared.backpack_grid import PANEL
from obsyc.agent.shared.item_pictures import CELL
from obsyc.agent.shared.l2.backpack_panel import BackpackPanel

SHEET_COLUMNS, SHEET_ROWS = 10, 5  # of the picture kept of cells that could not be named


class BackpackVision(BackpackPanel):
    """The panel, as the scan uses it."""

    def __init__(self, ops: BasicOps):
        super().__init__(ops, "背包扫描", "扫描")

    def keep_cells(self, reason: str, cells: Sequence[Frame], details: dict[str, object]) -> None:
        """Keep a picture of ``cells``, twice as large and row by row, for a later look at them."""
        sheet = np.full((720, 1280, 3), PANEL, np.uint8)
        for index, cell in enumerate(cells[:SHEET_COLUMNS * SHEET_ROWS]):
            row, column = divmod(index, SHEET_COLUMNS)
            size = 2 * CELL
            sheet[row * size:(row + 1) * size, column * size:(column + 1) * size] = cv2.resize(
                cell, (size, size), interpolation=cv2.INTER_NEAREST)
        self._ops.diagnostic("bag_scan", reason, Observation(sheet), details)
