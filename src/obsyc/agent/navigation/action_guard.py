"""极简无重依赖可逆操作守卫（`ReversibleActionGuard`）。

正常完成时按 LIFO 逆序执行恢复回调；一旦前向动作、受保护流程或恢复中途遭遇取消或异常，
立即置 `invalidated = True` 并阻止盲目反向回滚，交由上层重定位兜底。
"""
from __future__ import annotations

from collections.abc import Callable


def _default_cancel_exc() -> BaseException:
    # 延迟导入 TaskStopped，保持本模块导入阶段零 OpenCV / numpy / ctypes 依赖。
    from obsyc.agent.task_control import TaskStopped

    return TaskStopped("stopped")


class ReversibleActionGuard:
    """轻量可逆相机/俯视/地图开关操作守卫。

    与 BPP `ReversibleCamera` 原则一致：
    - 进入前若 `is_cancelled()` 为真，立即置失效并抛出 `cancel_exc_factory()`
      （默认 `TaskStopped("stopped")`，避免取消信号被调用方 `except Exception:` 误吞）；
    - 正常退出按 LIFO 逆序执行全部恢复回调；若退出前或恢复中途触发取消，停止剩余恢复并置失效；
    - `apply`、受保护代码块或 `restore` 抛出异常时置失效且绝不盲目继续反向回滚。
    """

    def __init__(
        self,
        restore: Callable[[], None] | None = None,
        *,
        apply: Callable[[], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        on_invalidate: Callable[[], None] | None = None,
        cancel_exc_factory: Callable[[], BaseException] | None = None,
    ) -> None:
        self._apply = apply
        self._is_cancelled = is_cancelled
        self._on_invalidate = on_invalidate
        self._cancel_exc_factory: Callable[[], BaseException] = (
            cancel_exc_factory if cancel_exc_factory is not None else _default_cancel_exc
        )
        self._restore_stack: list[Callable[[], None]] = []
        if restore is not None:
            self._restore_stack.append(restore)
        self.applied: bool = apply is None
        self.restored: bool = False
        self.invalidated: bool = False

    def push_restore(self, restore: Callable[[], None]) -> None:
        """追加一步已完成操作对应的恢复回调（正常退出时按 LIFO 逆序执行）。"""
        self._restore_stack.append(restore)

    def invalidate(self) -> None:
        """显式将守卫置为失效，阻止退出时自动执行反向恢复（幂等）。"""
        if not self.invalidated:
            self.invalidated = True
            if self._on_invalidate is not None:
                self._on_invalidate()

    def __enter__(self) -> ReversibleActionGuard:
        if self._is_cancelled is not None and self._is_cancelled():
            self.applied = False
            self.invalidate()
            raise self._cancel_exc_factory()
        if self._apply is not None:
            try:
                self._apply()
            except BaseException:
                self.invalidate()
                raise
            self.applied = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: object,
    ) -> None:
        if exc_type is not None or self.invalidated or not self.applied:
            self.invalidate()
            return
        if self._is_cancelled is not None and self._is_cancelled():
            self.invalidate()
            return
        while self._restore_stack:
            if self._is_cancelled is not None and self._is_cancelled():
                self.invalidate()
                return
            fn = self._restore_stack.pop()
            try:
                fn()
            except BaseException:
                self.invalidate()
                raise
        self.restored = True


__all__ = ["ReversibleActionGuard"]
