"""Show read-only task progress while the game has focus."""
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
import sys


@contextmanager
def progress_overlay(runtime, *, on_focus_loss: Callable[[], None] | None = None) -> Generator[Callable[[str], None], None, None]:
    info = runtime.controller.info
    hwnd = info.get("hwnd") if isinstance(info, dict) else None
    if sys.platform != "win32" or not hwnd:
        yield lambda text: None
        return

    from obsyc.agent.recipe_hint_window import (
        Overlay, configure_dpi, game_is_foreground, restore_dpi, service_messages,
    )

    prev_dpi = configure_dpi()
    try:
        with closing(Overlay()) as overlay:
            def show(text: str) -> None:
                service_messages()
                if game_is_foreground(hwnd):
                    overlay.display(hwnd, text)
                else:
                    if on_focus_loss is not None:
                        on_focus_loss()
                    overlay.hide()

            yield show
    finally:
        restore_dpi(prev_dpi)
