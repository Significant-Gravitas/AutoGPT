import importlib
import multiprocessing

from backend.app import run_processes
from backend.copilot.swap_service import SwapCredentialService


def main():
    """
    Run the database service, and beside it the one the credential swap proxy
    calls: that one needs the same database and encryption key, and keeping it
    here keeps the proxy off every other method DatabaseManager exposes.
    """
    # Start SwapCredentialService before importing DatabaseManager and keep
    # forkserver's preload list empty so the swap child does not inherit
    # DatabaseManager's server handlers.
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_forkserver_preload([])

    swap = SwapCredentialService().set_log_level("warning")
    swap.start(background=True)
    try:
        db_manager_mod = importlib.import_module("backend.data.db_manager")
        run_processes(db_manager_mod.DatabaseManager())
    finally:
        swap.stop()


if __name__ == "__main__":
    main()
