"""Which Sandbox environment a key and secret belong to, checked before either is sent.

Sandbox gives test and production keys of their own, on hosts of their own:
https://developer.sandbox.co.in/guides/developer-resources/environments
A key's prefix names its environment, so the key picks the host and a test key
never reaches production. A pair that can't work is refused here, with nothing
sent anywhere.
"""

import re
from typing import Literal

from pydantic import BaseModel

from backend.sdk import UserPasswordCredentials

from ._errors import SandboxError

Environment = Literal["test", "live"]

HOSTS: dict[Environment, str] = {
    "test": "https://test-api.sandbox.co.in",
    "live": "https://api.sandbox.co.in",
}

_KEY = re.compile(r"key_(test|live)_[A-Za-z0-9_\-]+")
_SECRET_ENVIRONMENT = re.compile(r"secret_(test|live)_")
# What may go out as a header value: printable ASCII with no spaces.
HEADER_SAFE = re.compile(r"[\x21-\x7e]+")
_NEW_KEY = (
    "In Sandbox's console, open Settings > API Keys, make a new key and connect "
    "Sandbox again with it."
)


class SandboxKeys(BaseModel):
    key: str
    secret: str
    environment: Environment

    @property
    def host(self) -> str:
        return HOSTS[self.environment]


def sandbox_keys(credentials: UserPasswordCredentials) -> SandboxKeys:
    key = credentials.username.get_secret_value().strip()
    secret = credentials.password.get_secret_value().strip()
    if not key or not secret:
        raise SandboxError(
            "Enter the Sandbox API key as the username and the API secret as the "
            f"password. {_NEW_KEY}",
            401,
        )
    if key.startswith("secret_") or secret.startswith("key_"):
        raise SandboxError(
            "The Sandbox API key and secret look swapped: the key (key_live_... or "
            "key_test_...) goes in the username and the secret in the password. "
            "Connect Sandbox again with them the other way round.",
            401,
        )
    match = _KEY.fullmatch(key)
    if not match:
        raise SandboxError(
            "This is not a Sandbox API key: they start with key_live_ for "
            "production or key_test_ for the test environment. Check that the "
            f"username holds the key, not a login. {_NEW_KEY}",
            401,
        )
    environment: Environment = "test" if match.group(1) == "test" else "live"
    _check_secret(secret, environment)
    return SandboxKeys(key=key, secret=secret, environment=environment)


def _check_secret(secret: str, environment: Environment) -> None:
    if not HEADER_SAFE.fullmatch(secret):
        raise SandboxError(
            "The Sandbox API secret has spaces or characters that no secret has. "
            f"Copy it again. {_NEW_KEY}",
            401,
        )
    named = _SECRET_ENVIRONMENT.match(secret)
    if named and named.group(1) != environment:
        other: Environment = "live" if environment == "test" else "test"
        raise SandboxError(
            f"This Sandbox API key is for {_where(environment)}, but the secret is "
            f"for {_where(other)}. Use the secret that was made with this key.",
            401,
        )


def _where(environment: Environment) -> str:
    return "the test environment" if environment == "test" else "production"
