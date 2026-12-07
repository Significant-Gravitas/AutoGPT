#!/usr/bin/env python3
"""Single-container entry point for database-manager + SwapCredentialService.

Starting ``SwapCredentialService`` before importing ``DatabaseManager`` and
clearing multiprocessing's forkserver preload list prevents the child process
from importing ``DatabaseManager``'s ~380 server handlers (~260 MiB saved).
"""

from __future__ import annotations

import multiprocessing


def main() -> None:
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_forkserver_preload([])

    from backend.app import run_processes
    from backend.copilot.swap_service import SwapCredentialService

    swap = SwapCredentialService().set_log_level("warning")
    swap.start(background=True)
    try:
        from backend.data.db_manager import DatabaseManager

        run_processes(DatabaseManager())
    finally:
        swap.stop()


if __name__ == "__main__":
    main()
