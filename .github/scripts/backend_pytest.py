import gc
import importlib
import sys


def main() -> int:
    # Coverage excludes generated Prisma code, but tracing construction of its
    # 47,000 TypedDicts still adds tens of seconds on Python 3.12.
    importlib.import_module("prisma")
    if any(name == "backend" or name.startswith("backend.") for name in sys.modules):
        raise RuntimeError(
            "Prisma preload imported backend code before coverage started"
        )

    gc.collect()
    gc.freeze()
    try:
        import pytest

        return int(pytest.main(sys.argv[1:]))
    finally:
        gc.unfreeze()


if __name__ == "__main__":
    sys.exit(main())
