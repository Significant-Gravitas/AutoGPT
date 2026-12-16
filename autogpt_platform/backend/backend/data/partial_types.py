import importlib
import importlib.util
import shutil
import sys
from pathlib import Path


def _clear_stale_split_models() -> None:
    """Remove an old optimized ``prisma/models/`` package when ``prisma generate``
    has just rendered a fresh ``prisma/models.py`` beside it."""
    spec = importlib.util.find_spec("prisma")
    if spec is None or not spec.submodule_search_locations:
        return
    prisma_dir = Path(next(iter(spec.submodule_search_locations)))
    models_pkg = prisma_dir / "models"
    if (prisma_dir / "models.py").is_file() and models_pkg.is_dir():
        shutil.rmtree(models_pkg)
        for key in list(sys.modules):
            if key == "prisma.models" or key.startswith("prisma.models."):
                sys.modules.pop(key, None)
        importlib.invalidate_caches()


_clear_stale_split_models()
prisma_models = importlib.import_module("prisma.models")


class StoreAgentWithRank(prisma_models.StoreAgent):
    rank: float
