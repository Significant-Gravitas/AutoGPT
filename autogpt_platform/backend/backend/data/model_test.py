from datetime import datetime, timezone

import pytest
from prisma.models import User as PrismaUser
from pydantic import SecretStr

from backend.data.credential_scope import ServerTarget
from backend.data.model import (
    APIKeyCredentials,
    CredentialsFieldInfo,
    HostScopedCredentials,
    NodeExecutionStats,
    User,
    UserPasswordCredentials,
)
from backend.util.exceptions import CredentialsExpiredError


class TestHostScopedCredentials:
    def test_host_scoped_credentials_creation(self):
        """Test creating HostScopedCredentials with required fields."""
        creds = HostScopedCredentials(
            provider="custom",
            host="api.example.com",
            headers={
                "Authorization": SecretStr("Bearer secret-token"),
                "X-API-Key": SecretStr("api-key-123"),
            },
            title="Example API Credentials",
        )

        assert creds.type == "host_scoped"
        assert creds.provider == "custom"
        assert creds.host == "api.example.com"
        assert creds.title == "Example API Credentials"
        assert len(creds.headers) == 2
        assert "Authorization" in creds.headers
        assert "X-API-Key" in creds.headers

    def test_get_headers_dict(self):
        """Test getting headers with secret values extracted."""
        creds = HostScopedCredentials(
            provider="custom",
            host="api.example.com",
            headers={
                "Authorization": SecretStr("Bearer secret-token"),
                "X-Custom-Header": SecretStr("custom-value"),
            },
        )

        headers_dict = creds.get_headers_dict()

        assert headers_dict == {
            "Authorization": "Bearer secret-token",
            "X-Custom-Header": "custom-value",
        }

    def test_matches_url_exact_host(self):
        """Test URL matching with exact host match."""
        creds = HostScopedCredentials(
            provider="custom",
            host="api.example.com",
            headers={"Authorization": SecretStr("Bearer token")},
        )

        assert creds.matches_url("https://api.example.com/v1/data")
        assert creds.matches_url("http://api.example.com/endpoint")
        assert not creds.matches_url("https://other.example.com/v1/data")
        assert not creds.matches_url("https://subdomain.api.example.com/v1/data")

    def test_matches_url_wildcard_subdomain(self):
        """Test URL matching with wildcard subdomain pattern."""
        creds = HostScopedCredentials(
            provider="custom",
            host="*.example.com",
            headers={"Authorization": SecretStr("Bearer token")},
        )

        assert creds.matches_url("https://api.example.com/v1/data")
        assert creds.matches_url("https://subdomain.example.com/endpoint")
        assert creds.matches_url("https://deep.nested.example.com/path")
        assert creds.matches_url("https://example.com/path")  # Base domain should match
        assert not creds.matches_url("https://example.org/v1/data")
        assert not creds.matches_url("https://notexample.com/v1/data")

    def test_matches_url_with_port_and_path(self):
        """Test URL matching with ports and paths."""
        creds = HostScopedCredentials(
            provider="custom",
            host="localhost",
            headers={"Authorization": SecretStr("Bearer token")},
        )

        # Non-standard ports require explicit port in credential host
        assert not creds.matches_url("http://localhost:8080/api/v1")
        assert creds.matches_url("https://localhost:443/secure/endpoint")
        assert creds.matches_url("http://localhost/simple")

    def test_matches_url_with_explicit_port(self):
        """Test URL matching with explicit port in credential host."""
        creds = HostScopedCredentials(
            provider="custom",
            host="localhost:8080",
            headers={"Authorization": SecretStr("Bearer token")},
        )

        assert creds.matches_url("http://localhost:8080/api/v1")
        assert not creds.matches_url("http://localhost:3000/api/v1")
        assert not creds.matches_url("http://localhost/simple")

    def test_empty_headers_dict(self):
        """Test HostScopedCredentials with empty headers."""
        creds = HostScopedCredentials(
            provider="custom", host="api.example.com", headers={}
        )

        assert creds.get_headers_dict() == {}
        assert creds.matches_url("https://api.example.com/test")

    def test_credential_serialization(self):
        """Test that credentials can be serialized/deserialized properly."""
        original_creds = HostScopedCredentials(
            provider="custom",
            host="api.example.com",
            headers={
                "Authorization": SecretStr("Bearer secret-token"),
                "X-API-Key": SecretStr("api-key-123"),
            },
            title="Test Credentials",
        )

        # Serialize to dict (simulating storage)
        serialized = original_creds.model_dump()

        # Deserialize back
        restored_creds = HostScopedCredentials.model_validate(serialized)

        assert restored_creds.id == original_creds.id
        assert restored_creds.provider == original_creds.provider
        assert restored_creds.host == original_creds.host
        assert restored_creds.title == original_creds.title
        assert restored_creds.type == "host_scoped"

        # Check that headers are properly restored
        assert restored_creds.get_headers_dict() == original_creds.get_headers_dict()

    @pytest.mark.parametrize(
        "host,test_url,expected",
        [
            ("api.example.com", "https://api.example.com/test", True),
            ("api.example.com", "https://different.example.com/test", False),
            ("*.example.com", "https://api.example.com/test", True),
            ("*.example.com", "https://sub.api.example.com/test", True),
            ("*.example.com", "https://example.com/test", True),
            ("*.example.com", "https://example.org/test", False),
            # Non-standard ports require explicit port in credential host
            ("localhost", "http://localhost:3000/test", False),
            ("localhost:3000", "http://localhost:3000/test", True),
            ("localhost", "http://127.0.0.1:3000/test", False),
            # IPv6 addresses (frontend stores with brackets via URL.hostname)
            ("[::1]", "http://[::1]/test", True),
            ("[::1]", "http://[::1]:80/test", True),
            ("[::1]", "https://[::1]:443/test", True),
            ("[::1]", "http://[::1]:8080/test", False),  # Non-standard port
            ("[::1]:8080", "http://[::1]:8080/test", True),
            ("[::1]:8080", "http://[::1]:9090/test", False),
            ("[2001:db8::1]", "http://[2001:db8::1]/path", True),
            ("[2001:db8::1]", "https://[2001:db8::1]:443/path", True),
            ("[2001:db8::1]", "http://[2001:db8::ff]/path", False),
        ],
    )
    def test_url_matching_parametrized(self, host: str, test_url: str, expected: bool):
        """Parametrized test for various URL matching scenarios."""
        creds = HostScopedCredentials(
            provider="test",
            host=host,
            headers={"Authorization": SecretStr("Bearer token")},
        )

        assert creds.matches_url(test_url) == expected


class TestUserPasswordCredentialsScope:
    @pytest.mark.parametrize(
        "provider,scope,target,expected",
        [
            (
                "smtp",
                "smtp://smtp.example.com",
                ("smtp", "smtp.example.com", 587),
                True,
            ),
            ("smtp", "smtp://smtp.example.com", ("smtp", "203.0.113.7", 587), False),
            # The rule is the provider's: a database scope on an SMTP login,
            # or an SMTP scope on a database login, matches nothing
            (
                "smtp",
                "postgresql://db.example.com",
                ("postgresql", "db.example.com", 5432),
                False,
            ),
            (
                "database",
                "smtp://smtp.example.com",
                ("smtp", "smtp.example.com", 587),
                False,
            ),
            # A login with no scope, or a provider with no scope rule, matches nothing
            ("smtp", None, ("smtp", "smtp.example.com", 587), False),
            (
                "webshare_proxy",
                "smtp://smtp.example.com",
                ("smtp", "smtp.example.com", 587),
                False,
            ),
        ],
    )
    def test_matches_scope(
        self,
        provider: str,
        scope: str | None,
        target: tuple[str, str, int],
        expected: bool,
    ):
        creds = UserPasswordCredentials(
            provider=provider,
            username=SecretStr("user"),
            password=SecretStr("pass"),
            scope=scope,
        )
        scheme, host, port = target
        assert (
            creds.matches_scope(ServerTarget(scheme=scheme, host=host, port=port))
            is expected
        )

    def test_scope_survives_storage_round_trip(self):
        creds = UserPasswordCredentials(
            provider="database",
            username=SecretStr("user"),
            password=SecretStr("pass"),
            scope="postgresql://db.example.com:5432",
        )
        restored = UserPasswordCredentials.model_validate(creds.model_dump())
        assert restored.scope == "postgresql://db.example.com:5432"

    def test_login_saved_before_scopes_loads_without_one(self):
        restored = UserPasswordCredentials.model_validate(
            {"provider": "smtp", "username": "user", "password": "pass"}
        )
        assert restored.scope is None


class TestNodeExecutionStatsIadd:
    def test_adds_numeric_fields(self):
        a = NodeExecutionStats(input_token_count=100, output_token_count=50)
        b = NodeExecutionStats(input_token_count=200, output_token_count=30)
        a += b
        assert a.input_token_count == 300
        assert a.output_token_count == 80

    def test_none_does_not_overwrite(self):
        a = NodeExecutionStats(provider_cost=0.5, error="some error")
        b = NodeExecutionStats(provider_cost=None, error=None)
        a += b
        assert a.provider_cost == 0.5
        assert a.error == "some error"

    def test_none_is_skipped_preserving_existing_value(self):
        a = NodeExecutionStats(input_token_count=100)
        b = NodeExecutionStats()
        a += b
        assert a.input_token_count == 100

    def test_dict_fields_are_merged(self):
        a = NodeExecutionStats(
            cleared_inputs={"field1": ["val1"]},
        )
        b = NodeExecutionStats(
            cleared_inputs={"field2": ["val2"]},
        )
        a += b
        assert a.cleared_inputs == {"field1": ["val1"], "field2": ["val2"]}

    def test_returns_self(self):
        a = NodeExecutionStats()
        b = NodeExecutionStats(input_token_count=10)
        result = a.__iadd__(b)
        assert result is a

    def test_not_implemented_for_non_stats(self):
        a = NodeExecutionStats()
        result = a.__iadd__("not a stats")  # type: ignore[arg-type]
        assert result is NotImplemented

    def test_error_none_does_not_clear_existing_error(self):
        a = NodeExecutionStats(error="existing error")
        b = NodeExecutionStats(error=None)
        a += b
        assert a.error == "existing error"

    def test_provider_cost_none_does_not_clear_existing_cost(self):
        a = NodeExecutionStats(provider_cost=0.05)
        b = NodeExecutionStats(provider_cost=None)
        a += b
        assert a.provider_cost == 0.05

    def test_provider_cost_accumulates_when_both_set(self):
        a = NodeExecutionStats(provider_cost=0.01)
        b = NodeExecutionStats(provider_cost=0.02)
        a += b
        assert abs((a.provider_cost or 0) - 0.03) < 1e-9

    def test_provider_cost_first_write_from_none(self):
        a = NodeExecutionStats()
        b = NodeExecutionStats(provider_cost=0.05)
        a += b
        assert a.provider_cost == 0.05

    def test_provider_cost_type_first_write_from_none(self):
        """Writing provider_cost_type into a stats with None sets it."""
        a = NodeExecutionStats()
        b = NodeExecutionStats(provider_cost_type="characters")
        a += b
        assert a.provider_cost_type == "characters"

    def test_provider_cost_type_none_does_not_overwrite(self):
        """A None provider_cost_type from other must not clear an existing value."""
        a = NodeExecutionStats(provider_cost_type="tokens")
        b = NodeExecutionStats()
        a += b
        assert a.provider_cost_type == "tokens"


class TestUserFromDbConsent:
    @staticmethod
    def _row(**consent: datetime | str | None) -> PrismaUser:
        now = datetime(2026, 10, 2, tzinfo=timezone.utc)
        return PrismaUser.model_validate(
            {
                "id": "user-1",
                "email": "user@example.com",
                "emailVerified": True,
                "createdAt": now,
                "updatedAt": now,
                "metadata": "{}",
                "integrations": "",
                "maxEmailsPerDay": 3,
                "briefingFrequency": "WEEKLY",
                "alertsEnabled": True,
                "notifyOnStoreVerdict": True,
                "timezone": "not-set",
                "subscriptionTier": "NO_TIER",
                **consent,
            }
        )

    def test_maps_the_consent_fields(self):
        accepted_at = datetime(2026, 10, 2, 12, 0, tzinfo=timezone.utc)
        opted_out_at = datetime(2026, 10, 2, 12, 1, tzinfo=timezone.utc)

        user = User.from_db(
            self._row(
                termsAcceptedAt=accepted_at,
                termsVersion="2026-10",
                marketingOptOutAt=opted_out_at,
                marketingOptOutSource="signup",
            )
        )

        assert user.terms_accepted_at == accepted_at
        assert user.terms_version == "2026-10"
        assert user.marketing_opt_out_at == opted_out_at
        assert user.marketing_opt_out_source == "signup"

    def test_an_account_without_consent_maps_to_none(self):
        user = User.from_db(self._row())

        assert user.terms_accepted_at is None
        assert user.terms_version is None
        assert user.marketing_opt_out_at is None
        assert user.marketing_opt_out_source is None


@pytest.mark.parametrize(
    "expires_at, expired",
    [(None, False), (1_001, False), (999, True), (1_000, True)],
    ids=["none", "future", "past", "exactly-now"],
)
def test_api_key_is_expired(expires_at: int | None, expired: bool):
    creds = APIKeyCredentials(
        provider="openai", api_key=SecretStr("k"), expires_at=expires_at
    )
    assert creds.is_expired(now=1_000) is expired


@pytest.mark.parametrize(
    "expires_at, expired_on",
    [
        (1798675200, "2026-12-31 00:00"),
        # Out of datetime's range; the v1 API once stored any integer.
        (-(10**15), "1970-01-01 00:00"),
    ],
    ids=["date", "out-of-range"],
)
def test_api_key_expired_error_names_key_and_date(expires_at: int, expired_on: str):
    creds = APIKeyCredentials(
        provider="openai",
        api_key=SecretStr("sk-secret"),
        title="Work key",
        expires_at=expires_at,
    )
    error = creds.expired_error()
    assert isinstance(error, CredentialsExpiredError)
    assert str(error) == (
        f"API key 'Work key' expired on {expired_on} UTC. Add a new key."
    )
    assert "sk-secret" not in str(error)


@pytest.mark.parametrize(
    "zone, expired_on",
    [
        # The end of 31 December picked in Chicago is 05:59 UTC on 1 January.
        ("America/Chicago", "2026-12-31 23:59 CST"),
        ("UTC", "2027-01-01 05:59 UTC"),
        # Unset, or not a zone we know: UTC rather than no message at all.
        ("not-set", "2027-01-01 05:59 UTC"),
        ("../etc", "2027-01-01 05:59 UTC"),
        ("America", "2027-01-01 05:59 UTC"),
    ],
)
def test_api_key_expired_error_is_dated_in_the_users_zone(zone: str, expired_on: str):
    creds = APIKeyCredentials(
        provider="openai",
        api_key=SecretStr("k"),
        title="Work key",
        expires_at=1798783199,
    )
    assert str(creds.expired_error(zone)) == (
        f"API key 'Work key' expired on {expired_on}. Add a new key."
    )


def test_a_combined_credentials_field_keeps_its_saved_name_when_a_provider_joins():
    """Saved presets and triggers hold the AI blocks' credentials under the
    field name their first providers gave it. A provider added to the blocks
    must keep that name; a field that takes only some of them gets its own."""

    def field(*providers: str) -> CredentialsFieldInfo:
        return CredentialsFieldInfo(
            credentials_provider=frozenset(providers),
            credentials_types=frozenset({"api_key"}),
        )

    saved_name = "aiml_api-anthropic-groq-llama_api-ollama-open_router-openai-v0"
    original = saved_name.split("-")

    combined = CredentialsFieldInfo.combine(
        (field(*original, "xai", "added_later"), "all"),
    )
    assert set(combined) == {f"{saved_name}_api_key_credentials"}

    partial = CredentialsFieldInfo.combine((field("openai", "xai"), "partial"))
    assert set(partial) == {"openai-xai_api_key_credentials"}
