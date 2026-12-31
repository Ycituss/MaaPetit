from collections import Counter

import cv2
import numpy as np
import pytest

from obsyc.agent.orchard import OrchardError, Point, Tree
from obsyc.agent.orchard.harvest import HarvestLog, Receipts, feed_text, read_receipt, receipt_row, wood_rows


def test_catalog_wood_only_excludes_other_drops_and_generic_labels():
    assert wood_rows(["银杏木", "寒松木×2", "热木", "猴面包木", "龙血树木", "竹子", "树胶", "芒果", "木材"]) == {
        "银杏木": 1, "寒松木": 2, "热木": 1, "猴面包木": 1, "龙血树木": 1,
    }


def test_receipts_ignore_baseline_and_flicker():
    old = wood_rows(["碎木", "芒果", "树胶"])
    assert old == {"碎木":1}
    strip = np.zeros((109, 140), np.uint8)
    cv2.putText(strip, "AB", (33, 32), cv2.FONT_HERSHEY_SIMPLEX, .64, 255, 2)
    feed = Receipts(old, strip)
    for _ in range(5):
        assert not feed.observe(old, strip)
    assert not feed.observe(wood_rows(["热木×9"]), strip)
    assert not feed.observe(old, strip)
    new = wood_rows(["碎木", "碎木", "热木 × 2", "拾取"])
    assert not feed.observe(new, strip)
    assert feed.observe(new, strip) == {"碎木": 1, "热木": 2}
    assert not feed.observe(new, strip)


def test_unrelated_highlight_in_second_row_does_not_block_next_receipt():
    empty = np.zeros((720, 1280, 3), np.uint8)
    cv2.putText(empty,"BG",(72,472),cv2.FONT_HERSHEY_SIMPLEX,.76,(244,241,240),2)
    frame = empty.copy()
    cv2.putText(frame,"AB",(72,421),cv2.FONT_HERSHEY_SIMPLEX,.76,(244,241,240),2)
    hits = [("碎木",.98,(70,401,42,23)), ("芒果",.99,(72,450,42,25))]
    receipts = Receipts(*read_receipt(frame,1,hits))
    receipts.observe(*read_receipt(empty,1,[]))
    assert [receipts.observe(*read_receipt(frame, 1, hits)) for _ in range(3)] == [{}, {"碎木": 1}, {}]


@pytest.mark.parametrize("scale", [1., .9])
def test_same_item_on_consecutive_pages_and_ocr_dropout(scale):
    def panel(present):
        f = np.zeros((720,1280,3),np.uint8)
        if present:
            cy = round(360+53*scale)
            cv2.putText(f, "AB", (71,cy+8), cv2.FONT_HERSHEY_SIMPLEX,.73,(235,237,246),2)
        return feed_text(f, scale)
    visible, empty = panel(True), panel(False)
    one = Counter({"碎木":1})
    tracker = Receipts(one, visible)
    for _ in range(6):
        assert not tracker.observe(Counter(), visible)
    for _ in range(2):
        assert not tracker.observe(one, visible)
    for _ in range(3):
        tracker.observe(Counter(), empty)
        assert not tracker.observe(one, visible)
        assert tracker.observe(one, visible) == one
    assert receipt_row((69,round(360+42*scale),43,round(23*scale)),scale)
    assert not receipt_row((12,400,43,23),scale)
    assert not receipt_row((69,370,43,23),scale)
    assert not receipt_row((0,352,310,192),scale)


@pytest.mark.parametrize(("numbers", "valid"), [
    ((11, 10, 9), True), ((30, 27), True), ((11, 11), False),
    ((20, 19, 20), False), ((16, 15, 7), False), ((1,), False), ((), False),
])
def test_receipt_attribution_and_stamina_evidence(numbers, valid):
    tree = Tree("T01", Point(600, 180), 1, 40)
    book = HarvestLog()
    book.receive(Counter({"碎木": 3}))
    attempt = book.begin(tree, tree.stand())
    attempt.reserved, attempt.levels = 3, numbers
    assert attempt.hit is valid
    assert not book.confirmed
    book.receive(Counter({"热木": 1}), attempt)
    book.receive(Counter({"碎木": 1}), attempt, recovery=True)
    assert attempt.confirmed is valid
    saved = book.snapshot()
    assert saved["unassigned"] == ({"碎木": 3} if valid else {"碎木": 4, "热木": 1})
    assert saved["total_wood"] == 5
    assert saved["confirmed"] == ({"T01": {"热木": 1, "碎木": 1}} if valid else {})
    with pytest.raises(OrchardError, match="重复"):
        book.begin(Tree("other", Point(602, 178), 1, 40), tree.stand())
    book.begin(Tree("T02", Point(600, 218), 1, 40), Point(588, 233))
    with pytest.raises(OrchardError, match="不符"):
        book.receive(Counter({"热木": 1}), attempt)
    assert book.total.total() == 5


def test_late_third_page_and_ocr_dropout_cannot_end_early():
    strip = np.zeros((109, 140), np.uint8)
    tracker = Receipts(Counter(), strip.copy())
    cv2.putText(strip, "AB", (33, 32), cv2.FONT_HERSHEY_SIMPLEX, .64, 255, 2)
    for _ in range(3):
        assert not tracker.observe(Counter({"碎木": 1}), strip)
        assert tracker.observe(Counter({"碎木": 1}), strip) == {"碎木": 1}
        for _ in range(3):
            tracker.observe(Counter(), strip)
        assert not tracker.settled(4.8)
        for _ in range(3):
            tracker.observe(Counter(), np.zeros_like(strip))
        assert not tracker.settled(3.8)
    assert tracker.settled(4.3)


def test_progress_distinguishes_partial_work_from_confirmed_full_stamina_drop():
    log = HarvestLog()
    for i, (levels, wood) in enumerate([((2, 1, 0), 1), ((7, 6, 5, 4), 0),
                                        ((4, 4), 0), ((8, 7, 6, 5), 2)]):
        tree = Tree(f"T{i}", Point(654, 159 + i * 36), 1, 40.)
        attempt = log.begin(tree, tree.stand())
        attempt.reserved, attempt.levels = 3, levels
        if wood:
            log.receive(Counter({"碎木": wood}), attempt)
    saved = log.snapshot()
    assert [r["observed_cost"] for r in saved["attempts"]] == [2, 3, None, 3]
    assert [r["status"] for r in saved["attempts"]] == ["partial", "no_receipt", "unconfirmed", "verified"]
    assert saved["confirmed"] == {"T0": {"碎木": 1}, "T3": {"碎木": 2}}
    assert saved["total_wood"] == 3
