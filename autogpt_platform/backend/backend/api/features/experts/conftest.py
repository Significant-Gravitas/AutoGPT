"""The shipped expert roster, for tests that assert on its content.

The roster lives in the skills catalog (``autogpt_platform/catalog/experts``).
A run pointed at another catalog it cannot read (``SKILLS_CATALOG_PATH`` or a
configured repo) skips the roster-content tests; the bundled catalog failing
to load fails them.
"""

import httpx
import pytest

from backend.api.features.experts.roster import RosterError, load_roster
from backend.api.features.experts.roster_types import RosterEntry
from backend.api.features.store.skill_catalog_checkout import (
    catalog_checkout,
    catalog_overridden,
)
from backend.api.features.store.skill_catalog_release import CatalogError


@pytest.fixture(scope="session")
def real_roster() -> list[RosterEntry]:
    try:
        return load_roster(catalog_checkout().root)
    except (RosterError, CatalogError, OSError, httpx.HTTPError) as exc:
        if not catalog_overridden():
            raise
        pytest.skip(f"skills catalog roster unavailable: {exc}")


@pytest.fixture(scope="session")
def roster_by_name(real_roster: list[RosterEntry]) -> dict[str, RosterEntry]:
    return {entry["name"]: entry for entry in real_roster}
