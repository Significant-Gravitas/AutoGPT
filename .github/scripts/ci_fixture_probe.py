import asyncio
import gc
import os
import threading
import time
from types import AsyncGeneratorType


def pending_locations() -> list[str]:
    pending = []
    for item in gc.get_objects():
        if isinstance(item, asyncio.Task) and not item.done():
            pending.append((f"task {item.get_name()}", item.get_coro()))
        elif isinstance(item, AsyncGeneratorType) and item.ag_await is not None:
            pending.append(("active async generator", item))
    lines = []
    for label, coroutine in pending:
        lines.append(label)
        visited = set()
        while coroutine is not None and id(coroutine) not in visited:
            visited.add(id(coroutine))
            frame = (
                getattr(coroutine, "cr_frame", None)
                or getattr(coroutine, "gi_frame", None)
                or getattr(coroutine, "ag_frame", None)
            )
            if frame is not None:
                code = frame.f_code
                lines.append(f"  {code.co_filename}:{frame.f_lineno} in {code.co_name}")
            coroutine = (
                getattr(coroutine, "cr_await", None)
                or getattr(coroutine, "gi_yieldfrom", None)
                or getattr(coroutine, "ag_await", None)
            )
    return lines


def start() -> None:
    output = os.fdopen(os.dup(1), "w", buffering=1)

    def report() -> None:
        time.sleep(120)
        while True:
            try:
                print("CI fixture diagnostic: pending coroutine locations", file=output)
                print("\n".join(pending_locations()), file=output)
            except Exception as error:
                print(
                    f"CI fixture diagnostic failed: {type(error).__name__}", file=output
                )
            time.sleep(60)

    threading.Thread(target=report, name="ci-fixture-diagnostic", daemon=True).start()
