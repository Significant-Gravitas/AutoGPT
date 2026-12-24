"""Tests for the shared provider registry both LLM jobs are given.

The recommender picks from this list and the greeting promises
automations built on it, so the graceful-degradation guarantee — a
registry that still answers when block loading fails — is what keeps a
bad import from turning either job into a wrong answer.
"""

from types import SimpleNamespace

from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import providers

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


def test_provider_lines_omits_the_colon_for_undescribed_providers():
    lines = providers.provider_lines({"slack": "Team chat", "notion": None})

    assert lines == "- slack: Team chat\n- notion"


def test_provider_lines_is_empty_for_an_empty_registry():
    # The greeting prompt drops the whole integrations block on this, so
    # an empty string here is the difference between no constraint and a
    # constraint that names nothing.
    assert providers.provider_lines({}) == ""
