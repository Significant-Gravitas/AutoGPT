"""Keeps the neo4j driver from loading pandas and pyarrow, about 64 MB.

graphiti-core imports the neo4j driver even though our graphs are in FalkorDB,
and the driver loads numpy, pandas and pyarrow if they are installed, to accept
and return their types. Nothing here queries through that driver, so it gets
its own "not installed" values instead. ``backend/__init__.py`` calls this,
which puts it ahead of every import of neo4j. Other code that imports pandas or
pyarrow is not affected.
"""

import sys
from types import ModuleType

NEO4J_OPTIONAL_DEPS = "neo4j._optional_deps"


def skip_neo4j_optional_deps() -> None:
    module = ModuleType(NEO4J_OPTIONAL_DEPS)
    for name in ("np", "pd", "pa"):
        setattr(module, name, None)
    sys.modules.setdefault(NEO4J_OPTIONAL_DEPS, module)
