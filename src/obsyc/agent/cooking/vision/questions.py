"""What the game asks over the cooking screen once 开始烹饪 was clicked, before it cooks. So far that is one thing.

One more takes a detector of its own, as ``warning`` has one, its name in ``QuestionKind`` and a line in ``detect_question``.
Whoever looks whether the game asks something hears of it then, and the type check names those who have to say what the answer is.
"""
from __future__ import annotations

from typing import Literal, Protocol

from obsyc.agent.img_types import Frame

from obsyc.agent.cooking.vision.warning import QualityWarning

QuestionKind = Literal["high_quality"]


class Question(Protocol):
    """What is asked, what the log calls it, and where to click for a yes and for a no."""

    @property
    def kind(self) -> QuestionKind: ...

    @property
    def name(self) -> str: ...

    @property
    def confirm_point(self) -> tuple[int, int]: ...

    @property
    def cancel_point(self) -> tuple[int, int]: ...


class Questions(QualityWarning):
    """The detectors of all of them."""

    def detect_question(self, frame: Frame, *, allow_structural_fallback: bool = False) -> Question | None:
        """The question that is open, whichever it is. ``allow_structural_fallback``: its shape is enough, while its words
        are still fading."""
        return self.detect_high_quality_warning(frame, allow_structural_fallback=allow_structural_fallback)
