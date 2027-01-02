"""Every service is put on a side by somebody, before a run that nobody watches uses it."""

import pytest

from backend.blocks import get_blocks
from backend.integrations.mcp_catalog import get_mcp_catalog
from backend.integrations.providers import ProviderName
from backend.integrations.web_accounts import (
    KEEPS_WHAT_IS_THE_TEAMS,
    WAYS_TO_THE_WEB,
    keeps_what_is_the_teams,
    passes_questions_on,
    service_at,
)
from backend.sdk.registry import AutoRegistry


def _providers() -> set[str]:
    blocks = [block() for block in get_blocks().values()]
    fields = [
        info
        for block in blocks
        for info in block.input_schema.get_credentials_fields_info().values()
    ]
    names = {
        str(getattr(provider, "value", provider))
        for provider in (
            *ProviderName,
            *AutoRegistry.get_all_provider_names(),
            *(provider for info in fields for provider in info.provider),
        )
    }
    # Made up in `test/sdk/_config.py`, and still there when this runs after it.
    return names - {"test_api", "test_service"}


def test_every_service_is_on_a_list() -> None:
    """Fails for a new one. Does what an account there is asked reach somebody else, by
    a search, a page it opens, a look-up or a model? Then put it with the ways to the
    web. Can it hand back something of the team's, or what earlier use left there, such
    as runs, jobs, lists or a history? Then with those that keep it. Both can be."""
    listed = WAYS_TO_THE_WEB | KEEPS_WHAT_IS_THE_TEAMS
    # A server goes by its own name, not by how it is connected.
    services = _providers() - {"mcp"} | {entry.name for entry in get_mcp_catalog()}
    assert services - listed == set()
    assert {name for name in listed if name.startswith("mcp_")} <= services


@pytest.mark.parametrize(
    ("service", "passes_on", "keeps"),
    [
        ("tavily", True, False),
        ("exa", True, True),
        ("mcp_atomic_mail", False, True),
        ("mcp_monid", True, True),
        ("mcp_aimlapi", True, True),
        ("openai", True, False),
        ("zerobounce", True, False),
        ("google", False, True),
        ("database", False, True),
        ("http", True, True),
        ("mcp_zapier", True, True),
        # Nobody has said yet, so it is taken for both.
        ("added_tomorrow", True, True),
    ],
)
def test_which_side_a_service_is_on(service: str, passes_on: bool, keeps: bool) -> None:
    assert passes_questions_on(service) is passes_on
    assert keeps_what_is_the_teams(service) is keeps


def test_a_server_goes_by_its_name_in_the_catalog() -> None:
    assert service_at("https://mcp.linear.app/mcp") == "mcp_linear"
    assert service_at("https://mcp.example.com/mcp") == "mcp"
