import asyncio
import threading
import time
from unittest.mock import Mock, patch

import pytest
from tenacity import RetryError

from backend.util import retry as retry_module
from backend.util.retry import (
    ALERT_RATE_LIMIT_SECONDS,
    _interruptible_async_sleep,
    _interruptible_sleep,
    _rate_limiter_lock,
    _send_critical_retry_alert,
    _shutdown_event,
    conn_retry,
    continuous_retry,
    create_retry_decorator,
    is_shutting_down,
    should_send_alert,
    stop_retry_loops,
)

# Only catches a loop or sleep that ignored the shutdown and waited out its
# 30 s; a passing run returns at once, and a CI runner can stall a test for
# seconds.
_HANG_SECONDS = 10


@pytest.fixture(autouse=True)
def _reset_shutdown_event():
    """Keep the process-wide shutdown flag from leaking between tests."""
    _shutdown_event.clear()
    yield
    _shutdown_event.clear()


def test_conn_retry_sync_function():
    retry_count = 0

    @conn_retry("Test", "Test function", max_retry=2, max_wait=0.1)
    def test_function():
        nonlocal retry_count
        retry_count -= 1
        if retry_count > 0:
            raise ValueError("Test error")
        return "Success"

    retry_count = 2
    res = test_function()
    assert res == "Success"

    retry_count = 100
    with pytest.raises(ValueError) as e:
        test_function()
        assert str(e.value) == "Test error"


@pytest.mark.asyncio
async def test_conn_retry_async_function():
    retry_count = 0

    @conn_retry("Test", "Test function", max_retry=2, max_wait=0.1)
    async def test_function():
        nonlocal retry_count
        await asyncio.sleep(1)
        retry_count -= 1
        if retry_count > 0:
            raise ValueError("Test error")
        return "Success"

    retry_count = 2
    res = await test_function()
    assert res == "Success"

    retry_count = 100
    with pytest.raises(ValueError) as e:
        await test_function()
        assert str(e.value) == "Test error"


def test_conn_retry_sync_aborts_on_shutdown():
    """A shutdown request must stop the retry loop instead of exhausting it."""
    attempts = 0

    @conn_retry("Test", "Test function", max_retry=100, max_wait=30)
    def test_function():
        nonlocal attempts
        attempts += 1
        stop_retry_loops()  # signal shutdown mid-flight
        raise ConnectionError("Redis down")

    start = time.monotonic()
    with pytest.raises(ConnectionError):
        test_function()
    # Bails out near-immediately rather than running ~101 attempts / waiting 30s.
    assert attempts < 5
    assert time.monotonic() - start < _HANG_SECONDS


@pytest.mark.asyncio
async def test_conn_retry_async_aborts_on_shutdown():
    attempts = 0

    @conn_retry("Test", "Test function", max_retry=100, max_wait=30)
    async def test_function():
        nonlocal attempts
        attempts += 1
        stop_retry_loops()
        raise ConnectionError("Redis down")

    start = time.monotonic()
    with pytest.raises(ConnectionError):
        await test_function()
    assert attempts < 5
    assert time.monotonic() - start < _HANG_SECONDS


def test_create_retry_decorator_aborts_on_shutdown():
    attempts = 0

    @create_retry_decorator(max_attempts=100, max_wait=30)
    def always_failing_function():
        nonlocal attempts
        attempts += 1
        stop_retry_loops()
        raise ValueError("persistent failure")

    with pytest.raises(ValueError):
        always_failing_function()
    assert attempts < 5


def test_a_wait_passed_in_replaces_the_backoff(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(retry_module, "_interruptible_sleep", slept.append)

    @create_retry_decorator(
        max_attempts=3, wait=lambda retry_state: 10.0 * retry_state.attempt_number
    )
    def always_failing_function():
        raise ValueError("persistent failure")

    with pytest.raises(ValueError, match="persistent failure"):
        always_failing_function()

    assert slept == [10.0, 20.0]


def test_interruptible_sleep_returns_early_on_shutdown():
    stop_retry_loops()
    assert is_shutting_down()
    start = time.monotonic()
    _interruptible_sleep(30)
    assert time.monotonic() - start < _HANG_SECONDS


@pytest.mark.asyncio
async def test_interruptible_async_sleep_returns_early_on_shutdown():
    stop_retry_loops()
    start = time.monotonic()
    await _interruptible_async_sleep(30)
    assert time.monotonic() - start < _HANG_SECONDS


def test_continuous_retry_sync_stops_on_shutdown():
    """The infinite continuous_retry loop must exit when shutdown is requested."""
    attempts = 0

    @continuous_retry(retry_delay=30)
    def always_failing_function():
        nonlocal attempts
        attempts += 1
        stop_retry_loops()
        raise RuntimeError("never recovers")

    start = time.monotonic()
    # Returns instead of looping forever; no exception propagates.
    assert always_failing_function() is None
    assert attempts < 5
    assert time.monotonic() - start < _HANG_SECONDS


@pytest.mark.asyncio
async def test_continuous_retry_async_stops_on_shutdown():
    attempts = 0

    @continuous_retry(retry_delay=30)
    async def always_failing_function():
        nonlocal attempts
        attempts += 1
        stop_retry_loops()
        raise RuntimeError("never recovers")

    start = time.monotonic()
    assert await always_failing_function() is None
    assert attempts < 5
    assert time.monotonic() - start < _HANG_SECONDS


class TestRetryRateLimiting:
    """Test the rate limiting functionality for critical retry alerts."""

    def setup_method(self):
        """Reset rate limiter state before each test."""
        with _rate_limiter_lock:
            retry_module._alert_rate_limiter.clear()

    def test_should_send_alert_allows_first_occurrence(self):
        """Test that the first occurrence of an error allows alert."""
        exc = ValueError("test error")
        assert should_send_alert("test_func", exc, "test_context") is True

    def test_should_send_alert_rate_limits_duplicate(self):
        """Test that duplicate errors are rate limited."""
        exc = ValueError("test error")

        # First call should be allowed
        assert should_send_alert("test_func", exc, "test_context") is True

        # Second call should be rate limited
        assert should_send_alert("test_func", exc, "test_context") is False

    def test_should_send_alert_allows_different_errors(self):
        """Test that different errors are allowed even if same function."""
        exc1 = ValueError("error 1")
        exc2 = ValueError("error 2")

        # First error should be allowed
        assert should_send_alert("test_func", exc1, "test_context") is True

        # Different error should also be allowed
        assert should_send_alert("test_func", exc2, "test_context") is True

    def test_should_send_alert_allows_different_contexts(self):
        """Test that same error in different contexts is allowed."""
        exc = ValueError("test error")

        # First context should be allowed
        assert should_send_alert("test_func", exc, "context1") is True

        # Different context should also be allowed
        assert should_send_alert("test_func", exc, "context2") is True

    def test_should_send_alert_allows_different_functions(self):
        """Test that same error in different functions is allowed."""
        exc = ValueError("test error")

        # First function should be allowed
        assert should_send_alert("func1", exc, "test_context") is True

        # Different function should also be allowed
        assert should_send_alert("func2", exc, "test_context") is True

    def test_should_send_alert_respects_time_window(self):
        """Test that alerts are allowed again after the rate limit window."""
        exc = ValueError("test error")

        # First call should be allowed
        assert should_send_alert("test_func", exc, "test_context") is True

        # Immediately after should be rate limited
        assert should_send_alert("test_func", exc, "test_context") is False

        # Mock time to simulate passage of rate limit window
        current_time = time.time()
        with patch("backend.util.retry.time") as mock_time:
            # Simulate time passing beyond rate limit window
            mock_time.return_value = current_time + ALERT_RATE_LIMIT_SECONDS + 1
            assert should_send_alert("test_func", exc, "test_context") is True

    def test_should_send_alert_thread_safety(self):
        """Test that rate limiting is thread-safe."""
        exc = ValueError("test error")
        results = []

        def check_alert():
            result = should_send_alert("test_func", exc, "test_context")
            results.append(result)

        # Create multiple threads trying to send the same alert
        threads = [threading.Thread(target=check_alert) for _ in range(10)]

        # Start all threads
        for thread in threads:
            thread.start()

        # Wait for all threads to complete
        for thread in threads:
            thread.join()

        # Only one thread should have been allowed to send the alert
        assert sum(results) == 1
        assert len([r for r in results if r is True]) == 1
        assert len([r for r in results if r is False]) == 9

    @patch("backend.util.clients.get_notification_manager_client")
    def test_send_critical_retry_alert_rate_limiting(self, mock_get_client):
        """Test that _send_critical_retry_alert respects rate limiting."""
        mock_client = Mock()
        mock_get_client.return_value = mock_client

        exc = ValueError("spend_credits API error")

        # First alert should be sent
        _send_critical_retry_alert("spend_credits", 50, exc, "Service communication")
        assert mock_client.discord_system_alert.call_count == 1

        # Second identical alert should be rate limited (not sent)
        _send_critical_retry_alert("spend_credits", 50, exc, "Service communication")
        assert mock_client.discord_system_alert.call_count == 1  # Still 1, not 2

        # Different error should be allowed
        exc2 = ValueError("different API error")
        _send_critical_retry_alert("spend_credits", 50, exc2, "Service communication")
        assert mock_client.discord_system_alert.call_count == 2

    @patch("backend.util.clients.get_notification_manager_client")
    def test_send_critical_retry_alert_handles_notification_failure(
        self, mock_get_client
    ):
        """Test that notification failures don't break the rate limiter."""
        mock_client = Mock()
        mock_client.discord_system_alert.side_effect = Exception("Notification failed")
        mock_get_client.return_value = mock_client

        exc = ValueError("test error")

        # Should not raise exception even if notification fails
        _send_critical_retry_alert("test_func", 50, exc, "test_context")

        # Rate limiter should still work for subsequent calls
        assert should_send_alert("test_func", exc, "test_context") is False

    def test_error_signature_generation(self):
        """Test that error signatures are generated correctly for rate limiting."""
        # Test with long exception message (should be truncated to 100 chars)
        long_message = "x" * 200
        exc = ValueError(long_message)

        # Should not raise exception and should work normally
        assert should_send_alert("test_func", exc, "test_context") is True
        assert should_send_alert("test_func", exc, "test_context") is False

    def test_real_world_scenario_spend_credits_spam(self):
        """Test the real-world scenario that was causing spam."""
        # Simulate the exact error that was causing issues
        exc = Exception(
            "HTTP 500: Server error '500 Internal Server Error' for url 'http://autogpt-database-manager.prod-agpt.svc.cluster.local:8005/spend_credits'"
        )

        # First 50 attempts reach threshold - should send alert
        with patch(
            "backend.util.clients.get_notification_manager_client"
        ) as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client

            _send_critical_retry_alert(
                "_call_method_sync", 50, exc, "Service communication"
            )
            assert mock_client.discord_system_alert.call_count == 1

            # Next 950 failures should not send alerts (rate limited)
            for _ in range(950):
                _send_critical_retry_alert(
                    "_call_method_sync", 50, exc, "Service communication"
                )

            # Still only 1 alert sent total
            assert mock_client.discord_system_alert.call_count == 1

    @patch("backend.util.clients.get_notification_manager_client")
    def test_retry_decorator_with_excessive_failures(self, mock_get_client):
        """Test retry decorator behavior when it hits the alert threshold."""
        mock_client = Mock()
        mock_get_client.return_value = mock_client

        @create_retry_decorator(
            max_attempts=60, max_wait=0.1
        )  # More than EXCESSIVE_RETRY_THRESHOLD, but fast
        def always_failing_function():
            raise ValueError("persistent failure")

        with pytest.raises(ValueError):
            always_failing_function()

        # Should have sent exactly one alert at the threshold
        assert mock_client.discord_system_alert.call_count == 1


def test_a_retry_a_stop_ended_is_reported_then_raises_its_error(monkeypatch):
    """`gave_up` hears of retries a stop ended, once, after the last attempt,
    and the last attempt's error is raised as it would be without it, even
    when reporting fails. An error that isn't retried isn't reported."""
    monkeypatch.setattr(retry_module, "_interruptible_sleep", lambda _seconds: None)
    reported: list[tuple[int, str]] = []

    def gave_up(retry_state) -> None:
        reported.append(
            (retry_state.attempt_number, str(retry_state.outcome.exception()))
        )
        raise RuntimeError("the report failed too")

    attempts = 0

    @create_retry_decorator(
        max_attempts=3,
        retry_if=lambda error: isinstance(error, ConnectionError),
        gave_up=gave_up,
    )
    def call(kind: type[Exception]) -> None:
        nonlocal attempts
        attempts += 1
        raise kind(f"refused {attempts}")

    with pytest.raises(ConnectionError, match="refused 3"):
        call(ConnectionError)
    assert (attempts, reported) == (3, [(3, "refused 3")])

    attempts = 0
    with pytest.raises(ValueError, match="refused 1"):
        call(ValueError)
    assert (attempts, reported) == (1, [(3, "refused 3")])


def test_a_retry_that_doesnt_reraise_still_raises_retry_error_once_reported(
    monkeypatch,
):
    """With ``reraise=False``, retries a stop ended raise tenacity's
    ``RetryError``, holding the last attempt, as they do without `gave_up`,
    after `gave_up` has heard of them."""
    monkeypatch.setattr(retry_module, "_interruptible_sleep", lambda _seconds: None)
    reported: list[int] = []

    @create_retry_decorator(
        max_attempts=2,
        reraise=False,
        gave_up=lambda retry_state: reported.append(retry_state.attempt_number),
    )
    def call() -> None:
        raise ConnectionError("refused")

    with pytest.raises(RetryError) as raised:
        call()
    assert (reported, str(raised.value.last_attempt.exception())) == ([2], "refused")


@pytest.mark.parametrize("posts", [True, False], ids=["posted", "post-failed"])
def test_a_critical_alert_goes_out_from_a_thread_of_its_own(monkeypatch, posts):
    """The alert is posted by a thread of its own, so the code that raised it
    never waits on the notification service; the thread's client is closed
    as it ends, whether the post went out or not."""
    from backend.util.metrics import DiscordChannel

    posted: list[tuple[str, DiscordChannel, str]] = []
    closed: list[str] = []

    class Notifications:
        def discord_system_alert(self, message: str, channel: DiscordChannel):
            if not posts:
                raise ConnectionError("notification service out of reach")
            posted.append((message, channel, threading.current_thread().name))

        def close(self) -> None:
            closed.append(threading.current_thread().name)

    monkeypatch.setattr(
        "backend.util.clients.get_notification_manager_client",
        lambda: Notifications(),
    )

    retry_module.send_critical_alert_in_background("calls kept failing").join(
        timeout=_HANG_SECONDS
    )

    assert posted == (
        [("calls kept failing", DiscordChannel.PLATFORM, "critical-alert")]
        if posts
        else []
    )
    assert closed == ["critical-alert"]
