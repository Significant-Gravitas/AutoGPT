"""The app a sign-in names, as the chat's own "Connect your apps" card names
it (``sign_ins.app_named``)."""

import json

import pytest

from backend.copilot.tasks.rows import ToolCall, answered_call
from backend.copilot.tasks.sign_ins import app_named
from backend.copilot.tools.utils import build_missing_credentials_from_field_info
from backend.data.model import CredentialsFieldInfo
from backend.integrations.providers import ProviderName


def _block_asks_for(*providers: str) -> ToolCall:
    """A block's "Connect your apps" answer, its credentials written by the
    same serializer a block run uses, which names each app by its provider
    key title-cased ("Github")."""
    fields = {
        f"{provider}_credentials": CredentialsFieldInfo(
            credentials_provider=frozenset([ProviderName(provider)]),
            credentials_types=frozenset(["api_key"]),
            credentials_scopes=None,
        )
        for provider in providers
    }
    missing = build_missing_credentials_from_field_info(
        credential_fields=fields, matched_keys=set()
    )
    answer = {
        "type": "setup_requirements",
        "message": "To continue, please connect your account.",
        "setup_info": {
            "agent_id": "block",
            "agent_name": "Reader",
            "requirements": {
                "credentials": list(missing.values()),
                "inputs": [],
                "execution_modes": [],
            },
        },
    }
    # As the turn streams it: the tool's answer as JSON text.
    text = json.dumps(answer)
    return answered_call("call-run", "run_block", {}, sequence=1, answer=text)


@pytest.mark.parametrize(
    "providers, app",
    [
        (("github",), "GitHub"),
        (("openai",), "OpenAI"),
        (("linkedin",), "LinkedIn"),
        (("hubspot",), "HubSpot"),
        (("twitter",), "X"),
        (("reddit",), "Reddit"),
        (("google_maps",), "Google Maps"),
        (("github", "twitter"), "GitHub and X"),
    ],
)
def test_a_blocks_sign_in_names_the_app_as_the_chats_card_does(providers, app):
    """The card in the chat names each app its own way (GitHub, OpenAI, X):
    Home, the task card and Otto's email name it the same."""
    assert app_named(_block_asks_for(*providers)) == app
