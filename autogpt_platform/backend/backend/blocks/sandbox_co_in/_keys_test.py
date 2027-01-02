"""A key and secret are checked, and their environment found, before anything is sent."""

import pytest
from pydantic import SecretStr

from backend.blocks.sandbox_co_in._errors import SandboxError
from backend.blocks.sandbox_co_in._keys import sandbox_keys
from backend.sdk import UserPasswordCredentials


def pair(key: str, secret: str) -> UserPasswordCredentials:
    return UserPasswordCredentials(
        provider="sandbox_co_in",
        username=SecretStr(key),
        password=SecretStr(secret),
        title="Sandbox",
    )


@pytest.mark.parametrize(
    ("key", "secret", "environment", "host"),
    [
        (
            "key_test_abc123",
            "secret_test_def456",
            "test",
            "https://test-api.sandbox.co.in",
        ),
        ("key_live_abc123", "secret_live_def456", "live", "https://api.sandbox.co.in"),
        (
            " key_live_abc123\n",
            "\tsecret_live_def456 ",
            "live",
            "https://api.sandbox.co.in",
        ),
        # A secret in a shape the docs don't show is left for Sandbox to judge.
        ("key_live_abc123", "s3cr3t-Value_9", "live", "https://api.sandbox.co.in"),
    ],
)
def test_the_key_picks_its_environments_host(
    key: str, secret: str, environment: str, host: str
):
    keys = sandbox_keys(pair(key, secret))
    assert (keys.environment, keys.host) == (environment, host)
    assert (keys.key, keys.secret) == (key.strip(), secret.strip())


@pytest.mark.parametrize(
    ("key", "secret", "says"),
    [
        ("", "secret_live_def456", "Enter the Sandbox API key as the username"),
        ("key_live_abc123", "  ", "Enter the Sandbox API key as the username"),
        ("secret_live_def456", "key_live_abc123", "look swapped"),
        ("key_live_abc123", "key_live_abc123", "look swapped"),
        ("jsmith@example.com", "secret_live_def456", "This is not a Sandbox API key"),
        ("key_prod_abc123", "secret_live_def456", "This is not a Sandbox API key"),
        (
            "key_test_abc123",
            "secret_live_def456",
            "for the test environment, but the secret is for production",
        ),
        (
            "key_live_abc123",
            "secret_test_def456",
            "for production, but the secret is for the test environment",
        ),
        ("key_live_abc123", "secret live def456", "has spaces"),
    ],
)
def test_a_pair_that_cannot_work_is_refused_without_a_request(
    key: str, secret: str, says: str
):
    with pytest.raises(SandboxError) as refused:
        sandbox_keys(pair(key, secret))
    message = str(refused.value)
    assert says in message
    # Offers a reconnect, and never repeats what was entered.
    assert refused.value.status_code == 401
    assert "abc123" not in message and "def456" not in message
