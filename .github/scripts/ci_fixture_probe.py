import asyncio
import os
import threading
import time


def start() -> None:
    output = os.fdopen(os.dup(1), "w", buffering=1)

    def report() -> None:
        time.sleep(120)
        while True:
            try:
                tasks = list(asyncio.tasks._all_tasks)
                print("CI fixture diagnostic: pending coroutine locations", file=output)
                for task in tasks:
                    if task.done():
                        continue
                    print(f"task {task.get_name()}", file=output)
                    coroutine = task.get_coro()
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
                            print(
                                f"  {code.co_filename}:{frame.f_lineno} in {code.co_name}",
                                file=output,
                            )
                        coroutine = (
                            getattr(coroutine, "cr_await", None)
                            or getattr(coroutine, "gi_yieldfrom", None)
                            or getattr(coroutine, "ag_await", None)
                        )
            except Exception as error:
                print(
                    f"CI fixture diagnostic failed: {type(error).__name__}", file=output
                )
            time.sleep(60)

    threading.Thread(target=report, name="ci-fixture-diagnostic", daemon=True).start()
