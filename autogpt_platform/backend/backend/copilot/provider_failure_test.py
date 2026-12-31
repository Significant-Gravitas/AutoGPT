import time

import httpx
import pytest
from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from backend.copilot.provider_failure import (
    ProviderFailure,
    ProviderFailureKind,
    classify,
)
from backend.copilot.rate_limit import UserPaywalledError
from backend.util.exceptions import ExecutionFailureReason


def _api_error(
    cls,
    status: int,
    headers: dict[str, str] | None = None,
    body: object = None,
):
    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return cls("boom", response=response, body=body)


class TestXaiBadKey:
    """xAI answers a wrong or revoked key with a 400, not a 401."""

    def test_it_asks_for_the_key_to_be_reconnected(self) -> None:
        body = {
            "code": "invalid-argument",
            "error": "Incorrect API key provided. You can obtain an API key "
            "from https://console.x.ai.",
        }

        failure = classify(
            _api_error(BadRequestError, 400, body=body), auth_provider="xai"
        )

        assert failure is not None
        assert failure.kind == ProviderFailureKind.INVALID_CREDENTIAL

    def test_another_bad_request_is_still_ours(self) -> None:
        body = {"code": "invalid-argument", "error": "Unknown tool type"}

        failure = classify(
            _api_error(BadRequestError, 400, body=body), auth_provider="xai"
        )

        assert failure is None


class TestWhatTheFailureIs:
    @pytest.mark.parametrize(
        "exc, expected",
        [
            (_api_error(AuthenticationError, 401), ProviderFailureKind.AUTH_EXPIRED),
            (_api_error(PermissionDeniedError, 403), ProviderFailureKind.POLICY_DENIED),
            (_api_error(RateLimitError, 429), ProviderFailureKind.USAGE_LIMIT),
            (_api_error(NotFoundError, 404), ProviderFailureKind.MODEL_UNAVAILABLE),
            (_api_error(InternalServerError, 500), ProviderFailureKind.TRANSIENT),
            (_api_error(BadRequestError, 502), ProviderFailureKind.TRANSIENT),
        ],
    )
    def test_each_provider_refusal_gets_its_own_name(self, exc, expected) -> None:
        failure = classify(exc)
        assert failure is not None
        assert failure.kind is expected

    def test_a_connection_failure_is_worth_retrying(self) -> None:
        exc = APIConnectionError(request=httpx.Request("POST", "https://x"))
        failure = classify(exc)
        assert failure is not None
        assert failure.kind is ProviderFailureKind.TRANSIENT
        assert failure.retryable is True

    def test_a_paywall_is_the_same_denial_a_graph_run_reports(self) -> None:
        # Two names for one denial would split every downstream count in half.
        failure = classify(UserPaywalledError("Max plan required"))
        assert failure is not None
        assert failure.kind.value == ExecutionFailureReason.ENTITLEMENT_REQUIRED.value


class TestWhatIsNotTheProvidersFault:
    def test_our_own_bad_request_is_not_dressed_up_as_a_provider_refusal(self) -> None:
        # A 4xx we did not name is a request we built wrong. Calling it a
        # provider failure would send the user to reconnect a working account.
        assert classify(_api_error(BadRequestError, 400)) is None

    def test_an_ordinary_bug_is_left_alone(self) -> None:
        assert classify(ValueError("our bug")) is None


class TestWhatTheUserShouldDo:
    @pytest.mark.parametrize(
        "exc, retryable, reconnect",
        [
            (_api_error(AuthenticationError, 401), False, True),
            (_api_error(RateLimitError, 429), False, False),
            (_api_error(NotFoundError, 404), False, False),
            (_api_error(InternalServerError, 500), True, False),
        ],
    )
    def test_the_advice_matches_the_failure(self, exc, retryable, reconnect) -> None:
        failure = classify(exc)
        assert failure is not None
        assert failure.retryable is retryable
        assert failure.reconnect_fixes_it is reconnect

    def test_the_advice_travels_with_the_envelope(self) -> None:
        # Computed server-side so a second "is this retryable" cannot drift.
        part = classify(_api_error(AuthenticationError, 401)).as_part()
        assert part["retryable"] is False
        assert part["reconnectFixesIt"] is True
        assert part["kind"] == "auth_expired"


class TestWhenTheLimitLifts:
    def test_a_reported_duration_becomes_a_real_timestamp(self) -> None:
        exc = _api_error(RateLimitError, 429, {"x-ratelimit-reset-requests": "6m0s"})
        failure = classify(exc)
        assert failure is not None
        assert failure.resets_at is not None
        assert 300 < failure.resets_at - int(time.time()) <= 360

    def test_a_reported_epoch_is_passed_through(self) -> None:
        exc = _api_error(
            RateLimitError, 429, {"x-ratelimit-reset-requests": "1900000000"}
        )
        assert classify(exc).resets_at == 1900000000

    def test_token_resets_are_read_when_request_resets_are_absent(self) -> None:
        exc = _api_error(RateLimitError, 429, {"x-ratelimit-reset-tokens": "30s"})
        assert classify(exc).resets_at is not None

    @pytest.mark.parametrize("raw", ["", "soon", "12x", "tomorrow"])
    def test_an_unreadable_reset_is_dropped_rather_than_approximated(
        self, raw: str
    ) -> None:
        # A wrong time is worse than no time: the user schedules around it.
        exc = _api_error(RateLimitError, 429, {"x-ratelimit-reset-requests": raw})
        assert classify(exc).resets_at is None

    def test_no_reset_is_invented_when_the_provider_reported_none(self) -> None:
        assert classify(_api_error(RateLimitError, 429)).resets_at is None

    def test_a_duration_too_long_for_a_float_is_dropped(self) -> None:
        # 400 digits of seconds is infinite as a float, and int() of that
        # raises; the failure must still be named, with no reset time.
        exc = _api_error(
            RateLimitError, 429, {"x-ratelimit-reset-requests": "9" * 400 + "s"}
        )
        failure = classify(exc)
        assert failure is not None
        assert failure.resets_at is None

    def test_a_reset_no_date_can_hold_is_dropped(self) -> None:
        # Epoch milliseconds where seconds belong: a date tens of thousands of
        # years away, which the browser would count down to.
        exc = _api_error(
            RateLimitError, 429, {"x-ratelimit-reset-requests": "1900000000000"}
        )
        assert classify(exc).resets_at is None


class TestWhenAChatGPTLimitLifts:
    """ChatGPT reports its reset in the 429 itself, not ``x-ratelimit-reset-*``."""

    _FULL_WINDOW = {
        "x-codex-primary-used-percent": "100",
        "x-codex-primary-window-minutes": "300",
        "x-codex-primary-reset-at": "1788400000",
    }

    def test_the_error_body_names_the_reset(self) -> None:
        exc = _api_error(
            RateLimitError,
            429,
            self._FULL_WINDOW,
            body={"type": "usage_limit_reached", "resets_at": 1788452827},
        )
        failure = classify(exc, auth_provider="codex")
        assert failure is not None
        assert failure.as_part()["resetsAt"] == 1788452827

    def test_the_quota_headers_name_it_when_the_body_does_not(self) -> None:
        exc = _api_error(RateLimitError, 429, self._FULL_WINDOW)
        assert classify(exc, auth_provider="codex").resets_at == 1788400000

    def test_another_route_is_not_read_as_chatgpt(self) -> None:
        exc = _api_error(
            RateLimitError, 429, self._FULL_WINDOW, body={"resets_at": 1788452827}
        )
        assert classify(exc, auth_provider="platform").resets_at is None


class TestWhichChatGPT429:
    """ChatGPT says which 429 it sent. A spent quota stops the turn; requests
    arriving too fast clear in seconds, so that one is still retried."""

    _SPENT = {"type": "usage_limit_reached", "resets_at": 1796587534}

    @pytest.mark.parametrize(
        "headers, body, kind",
        [
            ({}, _SPENT, ProviderFailureKind.USAGE_LIMIT),
            (
                {
                    "x-codex-secondary-used-percent": "100",
                    "x-codex-secondary-window-minutes": "10080",
                },
                None,
                ProviderFailureKind.USAGE_LIMIT,
            ),
            ({}, {"type": "rate_limit_exceeded"}, ProviderFailureKind.TRANSIENT),
            ({}, None, ProviderFailureKind.TRANSIENT),
        ],
        ids=["body-says-spent", "window-full", "too-fast", "unsaid"],
    )
    def test_only_a_spent_quota_is_named_a_limit(
        self, headers: dict[str, str], body: object, kind: ProviderFailureKind
    ) -> None:
        exc = _api_error(RateLimitError, 429, headers, body=body)
        failure = classify(exc, auth_provider="codex")
        assert failure is not None
        assert failure.kind is kind
        assert failure.retryable is (kind is ProviderFailureKind.TRANSIENT)

    def test_another_routes_429_is_still_a_limit(self) -> None:
        exc = _api_error(RateLimitError, 429, body={"type": "rate_limit_exceeded"})
        failure = classify(exc, auth_provider="platform")
        assert failure is not None
        assert failure.kind is ProviderFailureKind.USAGE_LIMIT

    def test_a_spent_quota_is_told_with_when_it_lifts(self) -> None:
        failure = classify(
            _api_error(RateLimitError, 429, body=self._SPENT), auth_provider="codex"
        )
        assert failure is not None
        assert failure.message == (
            "This ChatGPT account has used up its plan's usage limit. It resets "
            "on Sunday 6 December at 20:05 UTC; until then, continue on another "
            "connection."
        )

    def test_with_no_reset_reported_none_is_invented(self) -> None:
        exc = _api_error(RateLimitError, 429, body={"type": "usage_limit_reached"})
        failure = classify(exc, auth_provider="codex")
        assert failure is not None
        assert failure.resets_at is None
        assert "resets on" not in failure.message
        assert "usage_limit_reached" not in failure.message

    def test_a_reset_no_date_can_hold_reads_as_none(self) -> None:
        # The wording runs inside the gateway's failure handler, so a reset it
        # cannot turn into a date must not raise there.
        exc = _api_error(
            RateLimitError,
            429,
            body={"type": "usage_limit_reached", "resets_at": 1796587534000},
        )
        failure = classify(exc, auth_provider="codex")
        assert failure is not None
        assert failure.kind is ProviderFailureKind.USAGE_LIMIT
        assert failure.resets_at is None
        assert "resets on" not in failure.message

    @pytest.mark.parametrize("kind", list(ProviderFailureKind))
    def test_only_a_spent_quota_is_the_persons_own_state(
        self, kind: ProviderFailureKind
    ) -> None:
        # Logged below error. An expired login can also be our token refresh
        # failing, which someone should see.
        failure = ProviderFailure(kind=kind, message="x")
        assert failure.expected is (kind is ProviderFailureKind.USAGE_LIMIT)


class TestWhichConnectionFailed:
    def test_the_envelope_names_the_connection_that_refused(self) -> None:
        failure = classify(
            _api_error(AuthenticationError, 401),
            auth_provider="codex",
            credential_id="cred-1",
        )
        assert failure is not None
        assert failure.as_part()["authProvider"] == "codex"
        assert failure.as_part()["credentialId"] == "cred-1"

    def test_a_humanized_message_survives_classification(self) -> None:
        # The baseline path already turns a bare connection error into
        # operator-useful advice; classifying must not throw that away.
        failure = classify(
            APIConnectionError(request=httpx.Request("POST", "https://x")),
            message="Can't reach the local LLM backend at http://x/v1.",
        )
        assert failure is not None
        assert "local LLM backend" in failure.message


class TestCodexFailuresSpeakToThePerson:
    """Codex failures carry an internal code as their message.

    ``codex_credential_busy`` is a log line. Shown to a user it explains
    nothing and suggests nothing.
    """

    def test_a_busy_connection_says_so_and_says_waiting_works(self) -> None:
        from backend.integrations.codex.transport import CodexCredentialBusyError

        failure = classify(
            CodexCredentialBusyError("codex_credential_busy"), auth_provider="codex"
        )
        assert failure is not None
        assert "codex_credential_busy" not in failure.message
        assert "briefly unavailable" in failure.message
        # Waiting is what clears it, so the retry affordance is honest.
        assert failure.retryable is True

    def test_the_message_does_not_blame_concurrent_chats(self) -> None:
        # Measured: concurrent chats on one credential do not contend. The
        # lease is contended by credential writes (token refresh), so telling
        # the user to close another chat would point at the wrong thing.
        from backend.integrations.codex.transport import CodexCredentialBusyError

        message = classify(CodexCredentialBusyError("x"), auth_provider="codex").message
        assert "only one" not in message.lower()

    def test_an_unusable_credential_points_at_reconnecting(self) -> None:
        from backend.integrations.codex.transport import CodexCredentialIntegrityError

        failure = classify(CodexCredentialIntegrityError("bad"), auth_provider="codex")
        assert failure is not None
        assert "Reconnect" in failure.message
        assert failure.reconnect_fixes_it is True

    def test_an_explicit_message_still_wins(self) -> None:
        from backend.integrations.codex.transport import CodexCredentialBusyError

        failure = classify(
            CodexCredentialBusyError("x"), auth_provider="codex", message="caller says"
        )
        assert failure.message == "caller says"

    @pytest.mark.parametrize(
        "exc, says",
        [
            (_api_error(AuthenticationError, 401), "sign-in has expired"),
            (_api_error(PermissionDeniedError, 403), "declined this request"),
            (_api_error(NotFoundError, 404), "isn't available on this ChatGPT"),
        ],
        ids=["auth_expired", "policy_denied", "model_unavailable"],
    )
    def test_a_chatgpt_refusal_is_told_in_the_persons_terms(
        self, exc: Exception, says: str
    ) -> None:
        # It lands on an error card, where a status line and a JSON body
        # would be all the person read.
        failure = classify(exc, auth_provider="codex")
        assert failure is not None
        assert says in failure.message

    def test_another_routes_refusal_keeps_its_own_words(self) -> None:
        failure = classify(
            _api_error(AuthenticationError, 401), auth_provider="platform"
        )
        assert failure is not None
        assert failure.message == "boom"


def test_an_xai_429_is_requests_arriving_too_fast_not_a_spent_quota() -> None:
    failure = classify(_api_error(RateLimitError, 429), auth_provider="xai")

    assert failure is not None
    assert failure.kind == ProviderFailureKind.TRANSIENT
