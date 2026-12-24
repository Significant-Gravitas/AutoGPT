import base64
import json

from cryptography.fernet import Fernet
from pydantic import SecretStr

from backend.integrations.codex.auth_bundle import CodexAuthBundleV1, CodexAuthTokensV1
from backend.integrations.codex.credential_codec import (
    bundle_from_credentials,
    credentials_from_bundle,
    restore_credentials,
)
from backend.util.encryption import JSONCryptor


def _jwt(payload: dict[str, object]) -> str:
    encoded = (
        base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    )
    return f"header.{encoded}.signature"


def _bundle(marker: str) -> tuple[CodexAuthBundleV1, tuple[str, str, str]]:
    id_token = _jwt(
        {
            "email": f"{marker}@example.com",
            "https://api.openai.com/auth": {"chatgpt_plan_type": "pro"},
        }
    )
    access_token = _jwt({"exp": 2_000_000_000})
    refresh_token = f"refresh-{marker}"
    bundle = CodexAuthBundleV1(
        tokens=CodexAuthTokensV1(
            id_token=SecretStr(id_token),
            access_token=SecretStr(access_token),
            refresh_token=SecretStr(refresh_token),
            account_id=f"account-{marker}",
        ),
        codex_runtime_version="0.144.4",
    )
    return bundle, (id_token, access_token, refresh_token)


def test_bundle_round_trips_through_oauth_credentials():
    bundle, tokens = _bundle("alpha")

    credentials = credentials_from_bundle(bundle)

    assert credentials.provider == "codex"
    # Sign-in and refresh are plain HTTP now, so the credentials manager owns
    # the token lifecycle instead of a Codex process.
    assert credentials.refresh_strategy == "oauth_handler"
    assert credentials.username == "alpha@example.com"
    assert credentials.access_token == SecretStr(tokens[1])
    assert bundle_from_credentials(credentials) == bundle
    assert all(token not in repr(credentials) for token in tokens)


def test_credentials_stored_before_the_http_switch_are_still_readable() -> None:
    """Grants written when the CLI owned refresh must not break on upgrade."""
    bundle, _ = _bundle("alpha")

    legacy = credentials_from_bundle(bundle).model_copy(
        update={"refresh_strategy": "provider_runtime"}
    )

    assert bundle_from_credentials(legacy) == bundle


def test_provider_state_round_trips_through_existing_encryption():
    bundle, tokens = _bundle("alpha")
    credentials = credentials_from_bundle(bundle)
    cryptor = JSONCryptor(Fernet.generate_key().decode())

    encrypted = cryptor.encrypt(credentials.model_dump())
    restored = restore_credentials(cryptor.decrypt(encrypted))

    assert all(token not in encrypted for token in tokens)
    assert restored.id == credentials.id
    assert bundle_from_credentials(restored) == bundle_from_credentials(credentials)
