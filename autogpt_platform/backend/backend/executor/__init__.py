from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .manager import ExecutionManager
    from .scheduler import Scheduler

__all__ = [
    "ExecutionManager",
    "Scheduler",
]


def __getattr__(name: str):
    if name == "ExecutionManager":
        from .manager import ExecutionManager

        globals()[name] = ExecutionManager
        return ExecutionManager
    if name == "Scheduler":
        from .scheduler import Scheduler

        globals()[name] = Scheduler
        return Scheduler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
