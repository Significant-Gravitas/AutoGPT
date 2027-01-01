"""Tests for the lists of what this platform connects that both LLM jobs
are given.

The recommender picks from these lists and the greeting promises
automations built on them, so the graceful-degradation guarantee — a
registry that still answers when block loading fails — is what keeps a
bad import from turning either job into a wrong answer.
"""

from types import SimpleNamespace

import pytest
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import providers
from backend.util.settings import Secrets

MODULE = "backend.api.features.onboarding_dump.providers"


def test_known_providers_pairs_each_id_with_its_description(mocker: MockerFixture):
    mocker.patch(f"{MODULE}.load_all_blocks")
    mocker.patch(f"{MODULE}.get_all_provider_names", return_value=["slack", "notion"])
    mocker.patch(
        f"{MODULE}.get_provider_description",
        side_effect={"slack": "Team chat", "notion": None}.get,
    )
    mocker.patch.object(providers.AutoRegistry, "get_provider", return_value=None)

    assert providers.known_providers() == {"slack": "Team chat", "notion": None}


def test_known_providers_still_answers_when_block_loading_fails(mocker: MockerFixture):
    # Statically registered providers are already on the registry, so a
    # broken block import costs the SDK-registered ones — not the list.
    mocker.patch(f"{MODULE}.load_all_blocks", side_effect=RuntimeError("bad import"))
    mocker.patch(f"{MODULE}.get_all_provider_names", return_value=["slack"])
    mocker.patch(f"{MODULE}.get_provider_description", return_value="Team chat")
    mocker.patch.object(providers.AutoRegistry, "get_provider", return_value=None)

    assert providers.known_providers() == {"slack": "Team chat"}


def test_known_providers_leaves_out_a_provider_registered_with_no_way_to_connect(
    mocker: MockerFixture,
):
    # Without its client id and secret an OAuth-only provider still registers
    # itself, but declares no auth type: nothing to connect. Slack is not in
    # AutoRegistry at all (its blocks declare its key), so it stays.
    mocker.patch(f"{MODULE}.load_all_blocks")
    mocker.patch(
        f"{MODULE}.get_all_provider_names",
        return_value=["slack", "todoist", "zendesk"],
    )
    mocker.patch(f"{MODULE}.get_provider_description", return_value=None)
    registered = {
        "todoist": SimpleNamespace(supported_auth_types={"api_key"}),
        "zendesk": SimpleNamespace(supported_auth_types=set()),
    }
    mocker.patch.object(
        providers.AutoRegistry, "get_provider", side_effect=registered.get
    )

    assert providers.known_providers() == {"slack": None, "todoist": None}


def test_the_real_registry_keeps_providers_it_does_not_hold(mocker: MockerFixture):
    # Slack and Stripe connect with keys their blocks declare and are never
    # registered with AutoRegistry, so the filter must keep them; a provider
    # the registry holds with no auth type is the only one dropped.
    mocker.patch(f"{MODULE}.load_all_blocks")
    mocker.patch.dict(
        providers.AutoRegistry._providers,
        {
            "unconfigured_oauth_only": SimpleNamespace(
                supported_auth_types=set(), description=None
            )
        },
    )

    known = providers.known_providers()

    assert "slack" in known
    assert "stripe" in known
    assert "unconfigured_oauth_only" not in known


def test_known_providers_with_every_block_loaded():
    # Nothing mocked: the registry as the app builds it. Providers outside it
    # stay, and an OAuth-only provider is known exactly when this
    # environment set its client id and secret.
    known = providers.known_providers()

    for name in ("slack", "stripe", "github"):
        assert name in known, name
    for name in ("quickbooks", "zendesk"):
        provider = providers.AutoRegistry.get_provider(name)
        assert provider is not None, name
        assert (name in known) == bool(provider.supported_auth_types), name


def test_a_catalog_service_is_listed_by_its_entry_name():
    services = providers.catalog_services([])

    assert services["mcp_shiprocket"] == "Shiprocket"
    assert services["mcp_clickup"] == "ClickUp"


@pytest.mark.parametrize(
    "built_in, entry",
    [("notion", "mcp_notion"), ("apollo", "mcp_apollo_io")],
)
def test_a_service_a_built_in_provider_connects_is_not_listed_again(
    built_in: str, entry: str
):
    assert entry in providers.catalog_services([])
    assert entry not in providers.catalog_services([built_in])


@pytest.mark.parametrize(
    "entry",
    [
        # Each customer's server is at an address of their own.
        "mcp_datadog",
        # Public docs, with nothing to sign in to.
        "mcp_aws_databases",
    ],
)
def test_a_service_the_connect_screen_cannot_connect_is_left_out(entry: str):
    assert entry not in providers.catalog_services([])


@pytest.mark.parametrize(
    "client_id, client_secret, is_set_up",
    [("id", "secret", True), ("id", "", False), ("", "secret", False), ("", "", False)],
)
def test_a_service_that_takes_only_our_own_app_is_listed_once_it_is_set_up(
    mocker: MockerFixture, client_id: str, client_secret: str, is_set_up: bool
):
    mocker.patch.object(
        providers,
        "settings",
        SimpleNamespace(
            secrets=Secrets(
                xero_client_id=client_id,
                xero_client_secret=client_secret,
                slack_mcp_client_id="",
                slack_mcp_client_secret="",
            )
        ),
    )

    services = providers.catalog_services([])

    assert ("mcp_xero" in services) is is_set_up
    # Slack's server needs an app to sign in with, but takes a token as well.
    assert "mcp_slack" in services


def test_provider_lines_omits_the_colon_for_undescribed_providers():
    lines = providers.provider_lines({"slack": "Team chat", "notion": None})

    assert lines == "- slack: Team chat\n- notion"


def test_provider_lines_is_empty_for_an_empty_registry():
    # The greeting prompt drops the whole integrations block on this, so
    # an empty string here is the difference between no constraint and a
    # constraint that names nothing.
    assert providers.provider_lines({}) == ""
