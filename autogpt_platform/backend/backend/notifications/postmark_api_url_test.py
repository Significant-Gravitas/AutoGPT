"""POSTMARK_API_URL: where both Postmark clients send. Postmark's own unless an
operator names another origin, such as a relay or the journeys stack's fake."""

import pytest
from postmarker.core import DEFAULT_API
from pydantic import ValidationError

from backend.notifications import email as delivery
from backend.util.settings import Config


def test_unset_is_the_api_postmarker_sends_to_by_default():
    assert Config.model_fields["postmark_api_url"].default == DEFAULT_API


@pytest.mark.parametrize(
    "configured, used",
    [
        pytest.param("", DEFAULT_API, id="blank"),
        pytest.param(
            "http://scripted_model:4010", "http://scripted_model:4010/", id="fake"
        ),
        pytest.param(
            " https://relay.example.com/ ", "https://relay.example.com/", id="relay"
        ),
    ],
)
def test_the_api_url_is_an_origin_ending_in_a_slash(
    configured: str, used: str, monkeypatch: pytest.MonkeyPatch
):
    # The environment outranks init arguments in Config, so the value goes there.
    monkeypatch.setenv("POSTMARK_API_URL", configured)
    assert Config().postmark_api_url == used


@pytest.mark.parametrize(
    "configured",
    [
        "relay.example.com",
        "ftp://relay.example.com",
        # postmarker's "/email" would replace the path.
        "https://relay.example.com/postmark",
        "https://relay.example.com/?stream=outbound",
        "https://token@relay.example.com",
        "https://relay.example.com:0",
        "https://relay.example.com:99999",
    ],
)
def test_a_url_mail_would_not_reach_as_written_refuses_to_start(
    configured: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("POSTMARK_API_URL", configured)
    with pytest.raises(ValidationError, match="postmark_api_url"):
        Config()


def test_both_clients_send_to_the_configured_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        delivery.settings.secrets, "postmark_server_api_token", "server-token"
    )
    monkeypatch.setattr(
        delivery.settings.config, "postmark_api_url", "http://scripted_model:4010/"
    )

    sender = delivery.EmailSender()

    assert sender.postmark is not None and sender.postmark_lookups is not None
    assert sender.postmark.root_api_url == "http://scripted_model:4010/"
    assert sender.postmark_lookups.root_api_url == "http://scripted_model:4010/"
