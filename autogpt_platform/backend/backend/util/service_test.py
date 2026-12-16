import asyncio
import contextlib
import inspect
import logging
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from functools import cached_property
from typing import Annotated, Any, Protocol, cast
from unittest.mock import AsyncMock, Mock

import httpx
import orjson
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prisma.errors import DataError, UniqueViolationError
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from backend.data.db_errors import DatabaseConnectionError
from backend.data.model import User
from backend.util import exceptions as shared_errors
from backend.util import retry as retry_module
from backend.util import service as service_module
from backend.util import service_rpc_models_test_support as rpc_models
from backend.util import tracing
from backend.util.exceptions import (
    ConflictError,
    DatabaseError,
    ExpertLimitExceededError,
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    GraphValidationError,
    MissingConfigError,
    NotFoundError,
    OrganizationBusyError,
    ScopeLocksBusyError,
    WebhookSetupUnavailableError,
)
from backend.util.process import AppProcess
from backend.util.service import (
    AppService,
    AppServiceClient,
    HTTPClientError,
    HTTPServerError,
    RemoteCallError,
    UnhealthyServiceError,
    _build_return_adapter,
    _usable_adapter,
    endpoint_to_async,
    expose,
    get_service_client,
    resolve_type_hints,
)
from backend.util.service_auth import internal_auth_headers

TEST_SERVICE_PORT = 8765


class ReviewLike(BaseModel):
    """Stand-in for a model that only the service module can name.

    Referenced by ``ServiceTest.list_reviews`` as a forward reference, which is
    what backend.data.human_review does for PendingHumanReviewModel.
    """

    id: str
    name: str = "review"


class _NotAPydanticType:
    """Resolvable name that pydantic cannot build a schema for."""

    def __init__(self, value: Any):
        self.value = value


def _returns_at_most_one_review() -> Annotated[list["ReviewLike"], Field(max_length=1)]:
    """Forward reference under Annotated: the constraint is part of the contract."""
    return [ReviewLike(id="0")]


class _SupportsGetReturn(Protocol):
    def _get_return(self, expected_return: TypeAdapter | None, result: Any) -> Any: ...


class _SupportsHandleCallMethodResponse(Protocol):
    def _handle_call_method_response(
        self, *, response: Any, method_name: str
    ) -> Any: ...


class ServiceTest(AppService):
    def __init__(self):
        super().__init__()
        self.fail_count = 0

    @classmethod
    def get_port(cls) -> int:
        return TEST_SERVICE_PORT

    def __enter__(self):
        # Start the service
        result = super().__enter__()

        # Wait for the service to be ready
        self.wait_until_ready()

        return result

    def wait_until_ready(self, timeout_seconds: int = 5):
        """Helper method to wait for a service to be ready using health check with retry."""
        client = get_service_client(
            ServiceTestClient, call_timeout=timeout_seconds, request_retry=True
        )
        client.health_check()  # This will retry until service is ready\

    @expose
    def add(self, a: int, b: int) -> int:
        return a + b

    @expose
    def subtract(self, a: int, b: int) -> int:
        return a - b

    @expose
    def fun_with_async(self, a: int, b: int) -> int:
        async def add_async(a: int, b: int) -> int:
            return a + b

        return self.run_and_wait(add_async(a, b))

    @expose
    def list_reviews(self, count: int) -> list["ReviewLike"]:
        """Quoted return annotation: unresolvable from backend.util.service."""
        return [ReviewLike(id=str(i)) for i in range(count)]

    @expose
    def failing_add(self, a: int, b: int) -> int:
        """Fails its first two calls, then adds: a retrying client that sent a
        method's error again would have its sum on the third attempt."""
        self.fail_count += 1
        if self.fail_count <= 2:
            raise RuntimeError(f"Intended error for testing {self.fail_count}/2")
        return a + b

    @expose
    def always_failing_add(self, a: int, b: int) -> int:
        """Method that always fails - for testing no retry when disabled"""
        raise RuntimeError("Intended error for testing")

    # Exposed functions defined in another module that uses
    # ``from __future__ import annotations`` (string annotations).
    echo_record = expose(rpc_models.echo_record)
    list_records = expose(rpc_models.list_records)


class ServiceTestClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return ServiceTest

    add = ServiceTest.add
    subtract = ServiceTest.subtract
    fun_with_async = ServiceTest.fun_with_async
    failing_add = ServiceTest.failing_add
    always_failing_add = ServiceTest.always_failing_add
    list_reviews = ServiceTest.list_reviews
    add_async = endpoint_to_async(ServiceTest.add)
    list_reviews_async = endpoint_to_async(ServiceTest.list_reviews)
    subtract_async = endpoint_to_async(ServiceTest.subtract)
    echo_record = endpoint_to_async(ServiceTest.echo_record)
    list_records = endpoint_to_async(ServiceTest.list_records)


def _port_nobody_listens_on() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


class _ServiceTestNowhere(ServiceTest):
    """The test service's type at a port nobody listens on, so only a call
    routed elsewhere is answered."""

    @classmethod
    def get_port(cls) -> int:
        return _port_nobody_listens_on()


class _RoutedServiceTestClient(ServiceTestClient):
    """Sends every call to `routed_to`, as a database manager client sends a
    call about a lease to the replica its id names."""

    routed_to = f"localhost:{TEST_SERVICE_PORT}"

    @classmethod
    def get_service_type(cls):
        return _ServiceTestNowhere

    @classmethod
    def route(cls, method_name: str, params: dict[str, Any]) -> str | None:
        return cls.routed_to


@pytest.fixture(scope="module")
def running_service_test(server):
    """One ``ServiceTest`` process for the tests that only call it.

    Each start is a cold process launch of several seconds, and none of these
    tests stops or restarts the service. Only
    ``test_a_method_error_is_its_answer_and_sent_once`` calls ``failing_add``,
    whose fail count lives in this process.
    """
    with ServiceTest():
        yield


@pytest.mark.asyncio
async def test_rpc_resolves_future_annotations_for_request_and_return(
    running_service_test,
):
    """A model-valued argument and a ``Model | None`` return declared with
    string annotations in another module must round-trip as models, not
    raw dicts, and ``None`` must survive."""
    client = get_service_client(ServiceTestClient)
    echoed = await client.echo_record(rpc_models.SampleRecord(id="r1", count=2))
    assert isinstance(echoed, rpc_models.SampleRecord)
    assert echoed.count == 3
    assert await client.echo_record(rpc_models.SampleRecord(id="missing")) is None
    listed = await client.list_records(["a", "b"])
    assert [r.id for r in listed] == ["a", "b"]
    assert all(isinstance(r, rpc_models.SampleRecord) for r in listed)


@pytest.mark.asyncio
async def test_service_creation(running_service_test):
    client = get_service_client(ServiceTestClient)
    assert client.add(5, 3) == 8
    assert client.subtract(10, 4) == 6
    assert client.fun_with_async(5, 3) == 8
    assert await client.add_async(5, 3) == 8
    assert await client.subtract_async(10, 4) == 6


def test_a_failed_health_check_is_a_503_logged_once(caplog):
    """A 503, not the 400 every ``ValueError`` gets; and the error, which logs
    itself when raised, is not logged again by the handler."""
    app = FastAPI()
    AppService._register_exception_handlers(app)

    @app.get("/health_check")
    async def health_check():
        raise UnhealthyServiceError("Database is not connected", log=False)

    with contextlib.closing(TestClient(app, raise_server_exceptions=False)) as raw:
        with caplog.at_level(logging.WARNING, logger=service_module.logger.name):
            response = raw.get("/health_check")

    assert response.status_code == 503
    assert response.json()["type"] == "UnhealthyServiceError"
    assert [r for r in caplog.records if r.name == service_module.logger.name] == []


def test_expert_lookup_errors_preserve_rpc_status_and_type():
    app = FastAPI()
    AppService._register_exception_handlers(app)

    @app.get("/missing-expert")
    def missing_expert():
        raise ExpertNotFoundError("expert-1")

    @app.get("/missing-expert-tenancy")
    def missing_expert_tenancy():
        raise ExpertPrivateTenancyNotFoundError("expert-1")

    raw = TestClient(app, raise_server_exceptions=False)
    missing_expert_response = raw.get("/missing-expert")
    missing_tenancy_response = raw.get("/missing-expert-tenancy")

    assert missing_expert_response.status_code == 404
    assert missing_expert_response.json()["type"] == "ExpertNotFoundError"
    assert missing_tenancy_response.status_code == 503
    assert (
        missing_tenancy_response.json()["type"] == "ExpertPrivateTenancyNotFoundError"
    )

    client = cast(
        _SupportsHandleCallMethodResponse,
        get_service_client(ServiceTestClient, request_retry=False),
    )
    with pytest.raises(ExpertNotFoundError, match="Expert expert-1 not found"):
        client._handle_call_method_response(
            response=missing_expert_response,
            method_name="resolve_private_expert_tenancy",
        )
    with pytest.raises(
        ExpertPrivateTenancyNotFoundError,
        match="Private tenancy for expert expert-1 not found",
    ):
        client._handle_call_method_response(
            response=missing_tenancy_response,
            method_name="resolve_private_expert_tenancy",
        )


def test_a_change_the_organization_was_too_busy_for_is_a_503():
    """Busy, not broken: the change was rolled back, so the server answers
    503, its message for the person who made it, rather than the catch-all's
    500."""
    app = FastAPI()
    AppService._register_exception_handlers(app)

    @app.post("/busy")
    def busy():
        raise OrganizationBusyError()

    response = TestClient(app, raise_server_exceptions=False).post("/busy")

    assert (response.status_code, response.json()["type"]) == (
        503,
        "OrganizationBusyError",
    )


def test_a_conflict_is_answered_as_a_409_not_a_server_error():
    """A conflict is the caller's to resolve, as a 409. Left to the catch-all
    it was a 500: logged as an error, and the server dropped the connection
    after it, which failed the caller's next call on that pooled connection."""
    app = FastAPI()
    AppService._register_exception_handlers(app)

    @app.post("/add_graph_execution_schedule")
    def add_graph_execution_schedule():
        raise ConflictError("Taken")

    response = TestClient(app, raise_server_exceptions=False).post(
        "/add_graph_execution_schedule"
    )

    assert response.status_code == 409
    assert response.json()["type"] == "ConflictError"
    client = cast(
        _SupportsHandleCallMethodResponse,
        get_service_client(ServiceTestClient, request_retry=False),
    )
    with pytest.raises(ConflictError, match="Taken"):
        client._handle_call_method_response(
            response=response, method_name="add_graph_execution_schedule"
        )


class TestDynamicClientConnectionHealing:
    """Test the DynamicClient connection healing logic"""

    def setup_method(self):
        """Setup for each test method"""
        # Create a mock service client type
        self.mock_service_type = Mock()
        self.mock_service_type.get_host.return_value = "localhost"
        self.mock_service_type.get_port.return_value = 8000

        self.mock_service_client_type = Mock()
        self.mock_service_client_type.get_service_type.return_value = (
            self.mock_service_type
        )

        # Create our test client with the real DynamicClient logic
        self.client = self._create_test_client()

    def _create_test_client(self):
        """Create a test client that mimics the real DynamicClient"""

        class TestClient:
            def __init__(self, service_client_type):
                service_type = service_client_type.get_service_type()
                host = service_type.get_host()
                port = service_type.get_port()
                self.base_url = f"http://{host}:{port}".rstrip("/")
                self._connection_failure_count = 0
                self._last_client_reset = 0

            def _create_sync_client(self) -> httpx.Client:
                return Mock(spec=httpx.Client)

            def _create_async_client(self) -> httpx.AsyncClient:
                return Mock(spec=httpx.AsyncClient)

            @cached_property
            def sync_client(self) -> httpx.Client:
                return self._create_sync_client()

            @cached_property
            def async_client(self) -> httpx.AsyncClient:
                return self._create_async_client()

            def _handle_connection_error(self, error: Exception) -> None:
                """Handle connection errors and implement self-healing"""
                self._connection_failure_count += 1
                current_time = time.time()

                # If we've had 3+ failures and it's been more than 30 seconds since last reset
                if (
                    self._connection_failure_count >= 3
                    and current_time - self._last_client_reset > 30
                ):

                    # Clear cached clients to force recreation on next access
                    if hasattr(self, "sync_client"):
                        delattr(self, "sync_client")
                    if hasattr(self, "async_client"):
                        delattr(self, "async_client")

                    # Reset counters
                    self._connection_failure_count = 0
                    self._last_client_reset = current_time

        return TestClient(self.mock_service_client_type)

    def test_client_caching(self):
        """Test that clients are cached via @cached_property"""
        # Get clients multiple times
        sync1 = self.client.sync_client
        sync2 = self.client.sync_client
        async1 = self.client.async_client
        async2 = self.client.async_client

        # Should return same instances (cached)
        assert sync1 is sync2, "Sync clients should be cached"
        assert async1 is async2, "Async clients should be cached"

    def test_connection_error_counting(self):
        """Test that connection errors are counted correctly"""
        initial_count = self.client._connection_failure_count

        # Simulate connection errors
        self.client._handle_connection_error(Exception("Connection failed"))
        assert self.client._connection_failure_count == initial_count + 1

        self.client._handle_connection_error(Exception("Connection failed"))
        assert self.client._connection_failure_count == initial_count + 2

    def test_no_reset_before_threshold(self):
        """Test that clients are NOT reset before reaching failure threshold"""
        # Get initial clients
        sync_before = self.client.sync_client
        async_before = self.client.async_client

        # Simulate 2 failures (below threshold of 3)
        self.client._handle_connection_error(Exception("Connection failed"))
        self.client._handle_connection_error(Exception("Connection failed"))

        # Clients should still be the same (no reset)
        sync_after = self.client.sync_client
        async_after = self.client.async_client

        assert (
            sync_before is sync_after
        ), "Sync client should not be reset before threshold"
        assert (
            async_before is async_after
        ), "Async client should not be reset before threshold"
        assert self.client._connection_failure_count == 2

    def test_no_reset_within_time_window(self):
        """Test that clients are NOT reset if within the 30-second window"""
        # Get initial clients
        sync_before = self.client.sync_client
        async_before = self.client.async_client

        # Set last reset to recent time (within 30 seconds)
        self.client._last_client_reset = time.time() - 10  # 10 seconds ago

        # Simulate 3+ failures
        for _ in range(3):
            self.client._handle_connection_error(Exception("Connection failed"))

        # Clients should still be the same (no reset due to time window)
        sync_after = self.client.sync_client
        async_after = self.client.async_client

        assert (
            sync_before is sync_after
        ), "Sync client should not be reset within time window"
        assert (
            async_before is async_after
        ), "Async client should not be reset within time window"
        assert self.client._connection_failure_count == 3

    def test_reset_after_threshold_and_time(self):
        """Test that clients ARE reset after threshold failures and time window"""
        # Get initial clients
        sync_before = self.client.sync_client
        async_before = self.client.async_client

        # Set last reset to old time (beyond 30 seconds)
        self.client._last_client_reset = time.time() - 60  # 60 seconds ago

        # Simulate 3+ failures to trigger reset
        for _ in range(3):
            self.client._handle_connection_error(Exception("Connection failed"))

        # Clients should be different (reset occurred)
        sync_after = self.client.sync_client
        async_after = self.client.async_client

        assert (
            sync_before is not sync_after
        ), "Sync client should be reset after threshold"
        assert (
            async_before is not async_after
        ), "Async client should be reset after threshold"
        assert (
            self.client._connection_failure_count == 0
        ), "Failure count should be reset"

    def test_reset_counters_after_healing(self):
        """Test that counters are properly reset after healing"""
        # Set up for reset
        self.client._last_client_reset = time.time() - 60
        self.client._connection_failure_count = 5

        # Trigger reset
        self.client._handle_connection_error(Exception("Connection failed"))

        # Check counters are reset
        assert self.client._connection_failure_count == 0
        assert self.client._last_client_reset > time.time() - 5  # Recently reset


class TestConnectionHealingIntegration:
    """Integration tests for the complete connection healing workflow"""

    def test_failure_count_reset_on_success(self):
        """Test that failure count would be reset on successful requests"""

        # This simulates what happens in _handle_call_method_response
        class ClientWithSuccessHandling:
            def __init__(self):
                self._connection_failure_count = 5

            def _handle_successful_response(self):
                # This is what happens in the real _handle_call_method_response
                self._connection_failure_count = 0

        client = ClientWithSuccessHandling()
        client._handle_successful_response()
        assert client._connection_failure_count == 0

    def test_thirty_second_window_timing(self):
        """Test that the 30-second window works as expected"""
        current_time = time.time()

        # Test cases for the timing logic
        test_cases = [
            (current_time - 10, False),  # 10 seconds ago - should NOT reset
            (current_time - 29, False),  # 29 seconds ago - should NOT reset
            (current_time - 31, True),  # 31 seconds ago - should reset
            (current_time - 60, True),  # 60 seconds ago - should reset
        ]

        for last_reset_time, should_reset in test_cases:
            failure_count = 3  # At threshold
            time_condition = current_time - last_reset_time > 30
            should_trigger_reset = failure_count >= 3 and time_condition

            assert (
                should_trigger_reset == should_reset
            ), f"Time window logic failed for {current_time - last_reset_time} seconds ago"


def test_cached_property_behavior():
    """Test that @cached_property works as expected for our use case"""
    creation_count = 0

    class TestCachedProperty:
        @cached_property
        def expensive_resource(self):
            nonlocal creation_count
            creation_count += 1
            return f"resource-{creation_count}"

    obj = TestCachedProperty()

    # First access should create
    resource1 = obj.expensive_resource
    assert creation_count == 1

    # Second access should return cached
    resource2 = obj.expensive_resource
    assert creation_count == 1  # No additional creation
    assert resource1 is resource2

    # Deleting the cached property should allow recreation
    delattr(obj, "expensive_resource")
    resource3 = obj.expensive_resource
    assert creation_count == 2  # New creation
    assert resource1 != resource3


def test_a_routed_call_goes_to_the_replica_it_names(running_service_test):
    """A call its client routes (`AppServiceClient.route`) goes to that
    address rather than the service's, where nobody listens here."""
    client = get_service_client(_RoutedServiceTestClient, request_retry=False)

    try:
        assert client.add(5, 3) == 8
    finally:
        client.close()


@pytest.mark.asyncio
async def test_an_async_routed_call_goes_to_the_replica_it_names(
    running_service_test,
):
    client = get_service_client(_RoutedServiceTestClient, request_retry=False)

    try:
        assert await client.add_async(5, 3) == 8
    finally:
        await client.aclose()


def test_a_routed_call_to_a_replica_that_is_gone_fails_in_a_few_tries(monkeypatch):
    """A routed call names one replica, and one that can't be reached is gone:
    the call fails after a few quick tries, never the long retry a call any
    replica could answer gets, so its caller learns in seconds and goes
    elsewhere."""
    monkeypatch.setattr(
        _RoutedServiceTestClient,
        "routed_to",
        f"localhost:{_port_nobody_listens_on()}",
    )
    client = get_service_client(_RoutedServiceTestClient, request_retry=True)
    started = time.monotonic()

    try:
        with pytest.raises(httpx.ConnectError):
            client.add(5, 3)
    finally:
        client.close()

    assert time.monotonic() - started < 10


@pytest.mark.parametrize(
    "hangs_up, raised",
    [
        # Hanging up on unread request bytes resets the connection, so the
        # client hears either.
        (True, (httpx.RemoteProtocolError, httpx.ReadError)),
        (False, httpx.ReadTimeout),
    ],
    ids=["hangs-up", "never-answers"],
)
def test_a_routed_call_that_may_have_reached_its_replica_is_not_sent_again(
    monkeypatch, hangs_up, raised
):
    """A lease call isn't always safe to repeat, so a routed call whose request
    went out is never sent again, whether the replica reads it and hangs up or
    never answers. One that never answers fails at the routed call's own read
    timeout (shortened here), not the usual call timeout."""
    monkeypatch.setattr(service_module, "ROUTED_CALL_READ_TIMEOUT_SECONDS", 1.0)
    accepted: list[socket.socket] = []
    done = threading.Event()
    with socket.socket() as listener:
        listener.bind(("localhost", 0))
        listener.listen()
        # A blocked accept() doesn't wake when the socket closes, so it polls.
        listener.settimeout(0.1)

        def answer_nothing() -> None:
            while not done.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                accepted.append(connection)
                connection.recv(65536)
                if hangs_up:
                    connection.close()

        replica = threading.Thread(target=answer_nothing, daemon=True)
        replica.start()
        monkeypatch.setattr(
            _RoutedServiceTestClient,
            "routed_to",
            f"localhost:{listener.getsockname()[1]}",
        )
        client = get_service_client(_RoutedServiceTestClient, request_retry=True)
        started = time.monotonic()
        try:
            with pytest.raises(raised):
                client.add(5, 3)
            elapsed = time.monotonic() - started
        finally:
            client.close()
            done.set()
            replica.join(10)
            for connection in accepted:
                connection.close()

    assert len(accepted) == 1
    assert elapsed < 10


def test_a_method_error_is_its_answer_and_sent_once(running_service_test):
    """A method's error, answered 500, is the call's answer: the retrying
    client raises it from the first attempt, where sending the call again
    would have had it succeed on the third."""
    client = get_service_client(ServiceTestClient, request_retry=True)

    with pytest.raises(RuntimeError, match="Intended error for testing 1/2"):
        client.failing_add(5, 3)


def test_service_no_retry_when_disabled(running_service_test):
    """Test that retry doesn't happen when disabled"""
    # Get client with retry disabled
    client = get_service_client(ServiceTestClient, request_retry=False)

    # This should fail immediately without retry
    with pytest.raises(RuntimeError, match="Intended error for testing"):
        client.always_failing_add(5, 3)


class TestHTTPErrorRetryBehavior:
    """A 4xx or 5xx answer whose error the client can't rebuild is raised as
    one of its own; neither is sent again unless the server said to ask
    again (`ASK_AGAIN_HEADER`)."""

    # Note: These tests access private methods for testing internal behavior
    # Type ignore comments are used to suppress warnings about accessing private methods

    def test_http_client_error_not_retried(self):
        """Test that 4xx errors are wrapped as HTTPClientError and not retried."""
        # Create a mock response with 404 status
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.json.return_value = {"message": "Not found"}
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404 Not Found", request=Mock(), response=mock_response
        )

        # Create client
        client = get_service_client(ServiceTestClient)
        dynamic_client = client

        # Test the _handle_call_method_response directly
        with pytest.raises(HTTPClientError) as exc_info:
            dynamic_client._handle_call_method_response(  # type: ignore[attr-defined]
                response=mock_response, method_name="test_method"
            )

        assert exc_info.value.status_code == 404
        assert "404" in str(exc_info.value)

    def test_http_server_error_is_wrapped(self):
        """Test that 5xx errors are wrapped as HTTPServerError."""
        # Create a mock response with 500 status
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.json.return_value = {"message": "Internal server error"}
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 Internal Server Error", request=Mock(), response=mock_response
        )

        # Create client
        client = get_service_client(ServiceTestClient)
        dynamic_client = client

        # Test the _handle_call_method_response directly
        with pytest.raises(HTTPServerError) as exc_info:
            dynamic_client._handle_call_method_response(  # type: ignore[attr-defined]
                response=mock_response, method_name="test_method"
            )

        assert exc_info.value.status_code == 500
        assert "500" in str(exc_info.value)

    def test_mapped_exception_preserves_original_type(self):
        """Test that mapped exceptions preserve their original type regardless of HTTP status."""
        # Create a mock response with ValueError in the remote call error
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "type": "ValueError",
            "args": ["Invalid parameter value"],
        }
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "400 Bad Request", request=Mock(), response=mock_response
        )

        # Create client
        client = get_service_client(ServiceTestClient)
        dynamic_client = client

        # Test the _handle_call_method_response directly
        with pytest.raises(ValueError) as exc_info:
            dynamic_client._handle_call_method_response(  # type: ignore[attr-defined]
                response=mock_response, method_name="test_method"
            )

        assert "Invalid parameter value" in str(exc_info.value)

    def test_prisma_data_error_reconstructed_correctly(self):
        """Test that DataError subclasses (e.g. UniqueViolationError) are
        reconstructed without crashing.

        Prisma's DataError.__init__ expects a dict `data` arg with
        a 'user_facing_error' key.  RPC serialization only preserves the
        string message via exc.args, so the client must wrap it in the
        expected dict structure.
        """
        for exc_type in [DataError, UniqueViolationError]:
            mock_response = Mock()
            mock_response.status_code = 400
            mock_response.json.return_value = {
                "type": exc_type.__name__,
                "args": ["Unique constraint failed on the fields: (`path`)"],
            }
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                "400 Bad Request", request=Mock(), response=mock_response
            )

            client = get_service_client(ServiceTestClient)

            with pytest.raises(exc_type) as exc_info:
                client._handle_call_method_response(  # type: ignore[attr-defined]
                    response=mock_response, method_name="test_method"
                )

            # The exception should have the message preserved
            assert "Unique constraint" in str(exc_info.value)
            # And should have the expected data structure (not crash)
            assert hasattr(exc_info.value, "data")
            assert isinstance(exc_info.value.data, dict)

    def test_graph_validation_error_preserves_node_errors(self):
        """GraphValidationError carries a structured ``node_errors`` mapping
        in addition to its top-level message.  The server-side error handler
        packs it into ``RemoteCallError.extras`` and the client-side handler
        rebuilds the exception with ``node_errors`` preserved — without this
        round-trip the copilot's credential-race fallback can't distinguish
        credential failures from other validation errors, and users get a
        generic error instead of the inline credentials setup card.
        """
        node_errors = {
            "some-node-id": {
                "credentials": "These credentials are required",
                "api_key": "Invalid credentials: not found",
            }
        }
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "type": "GraphValidationError",
            "args": ["Graph validation failed: 2 issues on 1 nodes"],
            "extras": {"node_errors": node_errors},
        }
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "400 Bad Request", request=Mock(), response=mock_response
        )

        client = cast(
            _SupportsHandleCallMethodResponse,
            get_service_client(ServiceTestClient),
        )

        with pytest.raises(GraphValidationError) as exc_info:
            client._handle_call_method_response(
                response=mock_response, method_name="test_method"
            )

        assert "Graph validation failed" in str(exc_info.value)
        assert exc_info.value.node_errors == node_errors

    def test_graph_validation_error_without_extras_still_deserializes(self):
        """Backwards-compat: old server responses without ``extras`` should
        still reconstruct a ``GraphValidationError`` — just with an empty
        ``node_errors`` mapping (matches current pre-fix behaviour)."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "type": "GraphValidationError",
            "args": ["Graph validation failed: 1 issues on 1 nodes"],
        }
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "400 Bad Request", request=Mock(), response=mock_response
        )

        client = cast(
            _SupportsHandleCallMethodResponse,
            get_service_client(ServiceTestClient),
        )

        with pytest.raises(GraphValidationError) as exc_info:
            client._handle_call_method_response(
                response=mock_response, method_name="test_method"
            )

        assert "Graph validation failed" in str(exc_info.value)
        assert exc_info.value.node_errors == {}

    def test_graph_validation_error_with_extras_but_null_node_errors(self):
        """When ``extras`` is present but ``node_errors`` is explicitly
        ``None``, the guard ``error_response.extras.node_errors if
        error_response.extras else None`` must still yield an empty
        ``node_errors`` mapping on the reconstructed exception."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "type": "GraphValidationError",
            "args": ["Graph validation failed: 1 issues on 1 nodes"],
            "extras": {"node_errors": None},
        }
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "400 Bad Request", request=Mock(), response=mock_response
        )

        client = cast(
            _SupportsHandleCallMethodResponse,
            get_service_client(ServiceTestClient),
        )

        with pytest.raises(GraphValidationError) as exc_info:
            client._handle_call_method_response(
                response=mock_response, method_name="test_method"
            )

        assert "Graph validation failed" in str(exc_info.value)
        # node_errors should default to empty dict when extras.node_errors is None
        assert exc_info.value.node_errors == {}

    def test_graph_validation_error_server_handler_packs_node_errors(self):
        """Server-side symmetry: ``_handle_internal_http_error`` must pack
        ``GraphValidationError.node_errors`` into the ``extras`` field so
        the client-side round-trip test above has something real to
        decode. Without this parity test, dropping the
        ``isinstance(exc, GraphValidationError)`` branch in the server
        handler would go unnoticed — the client tests mock the wire
        payload directly and wouldn't catch it.
        """
        node_errors = {
            "node-a": {
                "credentials": "These credentials are required",
                "api_key": "Invalid credentials: bad shape",
            },
            "node-b": {"token": "Unknown credentials #xyz"},
        }

        # Build the FastAPI exception handler and invoke it with a
        # real GraphValidationError.
        handler = AppService._handle_internal_http_error(status_code=400)
        exc = GraphValidationError(
            "Graph validation failed: 3 issues on 2 nodes",
            node_errors=node_errors,
        )
        # The handler signature takes (request, exc); request is unused
        # by our code path, so a Mock() is fine.
        json_response = handler(Mock(), exc)

        # The body is bytes-encoded JSON — decode and validate the
        # shape matches the RemoteCallError model.
        decoded = orjson.loads(bytes(json_response.body))
        rebuilt = RemoteCallError.model_validate(decoded)

        assert rebuilt.type == "GraphValidationError"
        assert rebuilt.args is not None
        assert "Graph validation failed" in str(rebuilt.args[0])
        assert rebuilt.extras is not None
        assert rebuilt.extras.node_errors == node_errors

    def test_graph_validation_error_round_trips_through_handlers(self):
        """Full round-trip: server handler packs a real
        ``GraphValidationError`` → client handler decodes and reconstructs
        the original exception with ``node_errors`` preserved.

        This closes the asymmetry between the server-packs and
        client-unpacks tests — if either side drifts, this test fails
        even when both one-sided tests pass.
        """
        node_errors = {
            "node-x": {"credentials": "These credentials are required"},
        }

        # Server side.
        handler = AppService._handle_internal_http_error(status_code=400)
        exc = GraphValidationError(
            "Graph validation failed: 1 issues on 1 nodes",
            node_errors=node_errors,
        )
        json_response = handler(Mock(), exc)
        wire_payload = orjson.loads(bytes(json_response.body))

        # Client side — replay the wire payload through the real
        # ``_handle_call_method_response``.
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = wire_payload
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "400 Bad Request", request=Mock(), response=mock_response
        )

        client = cast(
            _SupportsHandleCallMethodResponse,
            get_service_client(ServiceTestClient),
        )

        with pytest.raises(GraphValidationError) as exc_info:
            client._handle_call_method_response(
                response=mock_response, method_name="test_method"
            )

        assert "Graph validation failed" in str(exc_info.value)
        assert exc_info.value.node_errors == node_errors

    def test_client_error_status_codes_coverage(self):
        """Test that various 4xx status codes are all wrapped as HTTPClientError."""
        client_error_codes = [400, 401, 403, 404, 405, 409, 422, 429]

        for status_code in client_error_codes:
            mock_response = Mock()
            mock_response.status_code = status_code
            mock_response.json.return_value = {"message": f"Error {status_code}"}
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                f"{status_code} Error", request=Mock(), response=mock_response
            )

            client = get_service_client(ServiceTestClient)
            dynamic_client = client

            with pytest.raises(HTTPClientError) as exc_info:
                dynamic_client._handle_call_method_response(  # type: ignore
                    response=mock_response, method_name="test_method"
                )

            assert exc_info.value.status_code == status_code

    def test_server_error_status_codes_coverage(self):
        """Test that various 5xx status codes are all wrapped as HTTPServerError."""
        server_error_codes = [500, 501, 502, 503, 504, 505]

        for status_code in server_error_codes:
            mock_response = Mock()
            mock_response.status_code = status_code
            mock_response.json.return_value = {"message": f"Error {status_code}"}
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                f"{status_code} Error", request=Mock(), response=mock_response
            )

            client = get_service_client(ServiceTestClient)
            dynamic_client = client

            with pytest.raises(HTTPServerError) as exc_info:
                dynamic_client._handle_call_method_response(  # type: ignore
                    response=mock_response, method_name="test_method"
                )

            assert exc_info.value.status_code == status_code


class TestGracefulShutdownService(AppService):
    """Test service with slow endpoints for testing graceful shutdown"""

    @classmethod
    def get_port(cls) -> int:
        return 18999  # Use a specific test port

    def __init__(self):
        super().__init__()
        self.request_log = []
        self.cleanup_called = False
        self.cleanup_completed = False

    @expose
    async def slow_endpoint(self, duration: int = 5) -> dict:
        """Endpoint that takes time to complete"""
        start_time = time.time()
        self.request_log.append(f"slow_endpoint started at {start_time}")

        await asyncio.sleep(duration)

        end_time = time.time()
        result = {
            "message": "completed",
            "duration": end_time - start_time,
            "start_time": start_time,
            "end_time": end_time,
        }
        self.request_log.append(f"slow_endpoint completed at {end_time}")
        return result

    @expose
    def fast_endpoint(self) -> dict:
        """Fast endpoint for testing rejection during shutdown"""
        timestamp = time.time()
        self.request_log.append(f"fast_endpoint called at {timestamp}")
        return {"message": "fast", "timestamp": timestamp}

    def cleanup(self):
        """Override cleanup to track when it's called"""
        self.cleanup_called = True
        self.request_log.append(f"cleanup started at {time.time()}")

        # Call parent cleanup
        super().cleanup()

        self.cleanup_completed = True
        self.request_log.append(f"cleanup completed at {time.time()}")


@pytest.fixture(scope="function")
async def test_service():
    """Run the test service in a separate process"""

    service = TestGracefulShutdownService()
    service.start(background=True)

    # `wait_until_service_ready` raises when the port never answers. Without
    # the `finally`, the already-started child is orphaned: nothing stops it,
    # and `multiprocessing`'s atexit handler then joins it forever — so the
    # session prints its summary line and the process still never exits.
    try:
        base_url = f"http://localhost:{service.get_port()}"
        await wait_until_service_ready(base_url)
        yield service, base_url
    finally:
        service.stop()


# CI has no forkserver preload, so each child imports the backend cold: up to
# ~9.5 s on a runner. 90 s keeps ~10x margin; a ready service passes at once.
async def wait_until_service_ready(base_url: str, timeout: float = 90):
    start_time = time.time()
    while time.time() - start_time <= timeout:
        async with httpx.AsyncClient(timeout=5) as client:
            with contextlib.suppress(httpx.ConnectError):
                response = await client.get(f"{base_url}/health_check", timeout=5)

                if response.status_code == 200 and response.json() == "OK":
                    return

        await asyncio.sleep(0.5)

    raise RuntimeError(f"Service at {base_url} not available after {timeout} seconds")


async def send_slow_request(base_url: str) -> dict:
    """Send a slow request and return the result"""
    async with httpx.AsyncClient(timeout=30, headers=internal_auth_headers()) as client:
        response = await client.post(f"{base_url}/slow_endpoint", json={"duration": 5})
        assert response.status_code == 200
        return response.json()


@pytest.mark.asyncio
async def test_graceful_shutdown(test_service):
    """Test that AppService handles graceful shutdown correctly"""
    service, test_service_url = test_service

    # Start a slow request that should complete even after shutdown
    slow_task = asyncio.create_task(send_slow_request(test_service_url))

    # Give the slow request time to start
    await asyncio.sleep(1)

    # Send SIGTERM to the service process
    shutdown_start_time = time.time()
    service.process.terminate()  # This sends SIGTERM

    # Wait a moment for shutdown to start
    await asyncio.sleep(0.5)

    # Try to send a new request - should be rejected or connection refused
    try:
        async with httpx.AsyncClient(
            timeout=5, headers=internal_auth_headers()
        ) as client:
            response = await client.post(f"{test_service_url}/fast_endpoint", json={})
            # Should get 503 Service Unavailable during shutdown
            assert response.status_code == 503
            assert "shutting down" in response.json()["detail"].lower()
    except httpx.ConnectError:
        # Connection refused is also acceptable - server stopped accepting
        pass

    # The slow request should still complete successfully
    slow_result = await slow_task
    assert slow_result["message"] == "completed"
    assert 4.9 < slow_result["duration"] < 5.5  # Should have taken ~5 seconds

    # Wait for the service to fully shut down
    service.process.join(timeout=15)
    shutdown_end_time = time.time()

    # Verify the service actually terminated
    assert not service.process.is_alive()

    # Verify shutdown took reasonable time (slow request - 1s + cleanup)
    shutdown_duration = shutdown_end_time - shutdown_start_time
    assert 4 <= shutdown_duration <= 6  # ~5s request - 1s + buffer

    print(f"Shutdown took {shutdown_duration:.2f} seconds")
    print(f"Slow request completed in: {slow_result['duration']:.2f} seconds")


@pytest.mark.asyncio
async def test_health_check_during_shutdown(test_service):
    """Test that health checks behave correctly during shutdown"""
    service, test_service_url = test_service

    # Health check should pass initially
    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.get(f"{test_service_url}/health_check")
        assert response.status_code == 200

    # Send SIGTERM
    service.process.terminate()

    # Wait for shutdown to begin
    await asyncio.sleep(1)

    # Health check should now fail or connection should be refused
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{test_service_url}/health_check")
            # Could either get 503, 500 (unhealthy), or connection error
            assert response.status_code in [500, 503]
    except (httpx.ConnectError, httpx.ConnectTimeout):
        # Connection refused/timeout is also acceptable
        pass


def test_cleanup_of_a_service_stopped_before_run_finishes_the_chain(mocker):
    """A SIGTERM in a deploy's first moments reaches `cleanup()` before `run()`
    has created the shared loop (Sentry AUTOGPT-SERVER-ABN, A85, A7H, A54)."""
    process_cleanup = mocker.patch.object(AppProcess, "cleanup")

    _LoopService().cleanup()

    process_cleanup.assert_called_once_with()


def test_cleanup_stops_the_loop_run_created(mocker):
    process_cleanup = mocker.patch.object(AppProcess, "cleanup")
    service = _LoopService()
    service.shared_event_loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=service._run_shared_event_loop, daemon=True)
    loop_thread.start()

    service.cleanup()
    loop_thread.join(timeout=30)

    assert not loop_thread.is_alive()
    assert service.shared_event_loop.is_closed()
    process_cleanup.assert_called_once_with()


class _LoopService(AppService):
    @classmethod
    def get_port(cls) -> int:
        return 0


# ============================================================================
# Unit tests for DynamicClient._get_return
# ============================================================================


@pytest.mark.asyncio
async def test_a_pooled_call_survives_a_server_freeze_past_its_idle_time(
    keep_alive_service,
):
    """A call written into a pooled connection while the server is frozen past
    that connection's idle time is answered, not reset (httpx.ReadError)."""
    client = get_service_client(KeepAliveServiceClient)
    await asyncio.gather(*(client.ping() for _ in range(3)))
    # The service freezes from 4 s to 7 s of idle, across uvicorn's default 5 s
    # keep-alive, which it must outlive; the calls arrive mid-freeze.
    await get_service_client(KeepAliveServiceClient).hold_gil(after=4.0, seconds=3.0)
    await asyncio.sleep(5.5)

    assert await asyncio.gather(*(client.ping() for _ in range(3))) == [1, 1, 1]


@pytest.fixture
async def keep_alive_service():
    service = KeepAliveService()
    service.start(background=True)
    try:
        await wait_until_service_ready(f"http://localhost:{service.get_port()}")
        yield service
    finally:
        service.stop()


class KeepAliveService(AppService):
    @classmethod
    def get_port(cls) -> int:
        return 18998

    @expose
    def ping(self) -> int:
        return 1

    @expose
    def hold_gil(self, after: float, seconds: float) -> int:
        """Freeze every other thread for *seconds*, starting *after* seconds from
        now, as a full gen2 GC does: the event loop is then idle in select()."""
        timer = threading.Timer(after, _spin_holding_gil, args=(seconds,))
        timer.daemon = True
        timer.start()
        return 1


class KeepAliveServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return KeepAliveService

    ping = endpoint_to_async(KeepAliveService.ping)
    hold_gil = endpoint_to_async(KeepAliveService.hold_gil)


def _spin_holding_gil(seconds: float) -> None:
    # A spinning thread keeps the GIL until another has waited a whole switch
    # interval for it, so an interval this long hands it over only at the end.
    previous = sys.getswitchinterval()
    sys.setswitchinterval(seconds)
    try:
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            pass
    finally:
        sys.setswitchinterval(previous)


class TestGetReturn:
    """Direct unit tests for DynamicClient._get_return typed-return contract."""

    def _make_client(self) -> _SupportsGetReturn:
        return cast(_SupportsGetReturn, get_service_client(ServiceTestClient))

    def test_valid_dict_is_deserialized_to_user_model(self):
        """TypeAdapter(User) + valid dict → User model returned with .timezone accessible.

        User.model_config uses extra='ignore' so unknown fields (e.g. new columns added
        in a newer database-manager deploy) are silently dropped instead of raising
        ValidationError — making the RPC layer forward-compatible during rolling deploys.
        """
        now = datetime.now(timezone.utc).isoformat()
        valid_dict = {
            "id": "user-id",
            "email": "test@example.com",
            "created_at": now,
            "updated_at": now,
            "unknown_future_field": "some_value",  # simulates a new DB field during deploy
        }
        client = self._make_client()
        adapter = TypeAdapter(User)
        result = client._get_return(adapter, valid_dict)

        assert isinstance(result, User)
        assert result.timezone is not None

    def test_invalid_dict_falls_back_to_raw_result(self):
        """TypeAdapter(User) + invalid dict (missing required fields) → fallback returns raw dict."""
        invalid_dict = {"id": "user-id"}  # missing email, created_at, updated_at
        client = self._make_client()
        adapter = TypeAdapter(User)

        result = client._get_return(adapter, invalid_dict)
        assert result == invalid_dict


class TestForwardRefReturnAnnotation:
    """Regression tests for list["Model"] return annotations over the RPC.

    ``backend.data.human_review.get_pending_reviews_for_user`` is annotated
    ``-> list["PendingHumanReviewModel"]``. The client builds the TypeAdapter in
    backend.util.service, where that name does not exist, so before the fix the
    adapter was never fully defined and every call raised PydanticUserError inside
    ``_get_return`` and handed callers raw dicts.
    """

    @property
    def annotation(self):
        """The unresolved ``list["ReviewLike"]`` as the client sees it."""
        return inspect.signature(ServiceTest.list_reviews).return_annotation

    def test_annotation_is_unresolvable_from_the_service_module(self):
        """Guards the premise of the fix.

        Pydantic resolves a forward reference against the namespace of whoever
        builds the adapter. Built from backend.util.service — where the client
        builds it — the name is not in scope and there is no usable adapter.
        """
        assert _usable_adapter(self.annotation) is None

    def test_resolvable_annotation_is_adapted_without_resolution(self):
        """The ordinary case: nothing to resolve, so the annotation is used as-is."""
        adapter = _build_return_adapter(ServiceTest.add, int, "add")

        assert adapter is not None
        assert adapter.validate_python("3") == 3

    def test_build_return_adapter_resolves_the_forward_ref(self):
        """The declaring module's namespace is what makes the name resolvable."""
        adapter = _build_return_adapter(
            ServiceTest.list_reviews, self.annotation, "list_reviews"
        )
        assert adapter is not None
        assert adapter.validate_python([{"id": "1"}]) == [ReviewLike(id="1")]

    def test_build_return_adapter_resolves_through_an_async_stub(self):
        """endpoint_to_async wraps the endpoint, so resolution must unwrap it."""
        stub = ServiceTestClient.list_reviews_async
        adapter = _build_return_adapter(
            stub, inspect.signature(stub).return_annotation, "list_reviews"
        )
        assert adapter is not None
        assert adapter.validate_python([{"id": "1"}]) == [ReviewLike(id="1")]

    def test_get_return_deserializes_the_forward_ref_payload(self):
        """_get_return with that adapter returns models, not the raw dicts."""
        adapter = _build_return_adapter(
            ServiceTest.list_reviews, self.annotation, "list_reviews"
        )
        client = cast(_SupportsGetReturn, get_service_client(ServiceTestClient))
        result = client._get_return(adapter, [{"id": "1", "name": "first"}])
        assert result == [ReviewLike(id="1", name="first")]

    def test_unresolvable_annotation_yields_no_adapter(self):
        """A name nothing can resolve degrades to unvalidated results, not an error."""

        def never_defined() -> "NeverDefinedModel": ...  # type: ignore[name-defined] # noqa: F821

        annotation = inspect.signature(never_defined).return_annotation
        assert (
            _build_return_adapter(never_defined, list[annotation], "never_defined")
            is None
        )

    def test_annotated_metadata_survives_the_hint_resolution(self):
        """``get_type_hints`` drops Annotated metadata unless asked to keep it.

        Losing it here would hand back an adapter with a *different* validation
        contract — the max_length below would silently stop being enforced.
        """
        annotation = inspect.signature(_returns_at_most_one_review).return_annotation
        adapter = _build_return_adapter(
            _returns_at_most_one_review, annotation, "at_most_one_review"
        )

        assert adapter is not None
        assert adapter.validate_python([{"id": "0"}]) == [ReviewLike(id="0")]
        with pytest.raises(ValidationError):
            adapter.validate_python([{"id": "0"}, {"id": "1"}])

        resolved = resolve_type_hints(_returns_at_most_one_review)["return"]
        with pytest.raises(ValidationError):
            TypeAdapter(resolved).validate_python([{"id": "0"}, {"id": "1"}])

    def test_annotation_without_a_schema_yields_no_adapter(self, caplog):
        """Resolvable, but pydantic cannot build a schema: warn once, skip validation."""

        def returns_unschemable() -> "_NotAPydanticType": ...

        with caplog.at_level(logging.WARNING, logger="backend.util.service"):
            adapter = _build_return_adapter(
                returns_unschemable, _NotAPydanticType, "returns_unschemable"
            )

        assert adapter is None
        assert "has no usable TypeAdapter" in caplog.text


def _client_with_canned_response(payload: Any):
    """A real client whose HTTP transport answers every call with *payload*.

    Exercises the whole client path — adapter construction in ``__getattr__``,
    the HTTP round trip and ``_get_return`` — without a service process.
    """
    client = get_service_client(ServiceTestClient)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    inner = cast(Any, client)
    inner._sync_clients[ServiceTest.__name__] = httpx.Client(
        transport=transport, base_url=inner.base_url
    )
    inner._async_clients[None] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url
    )
    return client


def test_forward_ref_return_is_deserialized_over_the_rpc():
    """The sync client must hand back models, not the raw JSON list."""
    served = ServiceTest.list_reviews(cast(Any, None), 2)
    client = _client_with_canned_response([r.model_dump() for r in served])

    reviews = client.list_reviews(2)

    assert reviews == [ReviewLike(id="0"), ReviewLike(id="1")]
    assert all(isinstance(review, ReviewLike) for review in reviews)


@pytest.mark.asyncio
async def test_forward_ref_return_is_deserialized_over_the_async_rpc():
    """Same contract through the async stub, which wraps the endpoint."""
    client = _client_with_canned_response([{"id": "0"}])
    inner = cast(Any, client)
    # The async client is keyed by running event loop; reuse the mocked one.
    inner._async_clients[asyncio.get_running_loop()] = inner._async_clients[None]

    reviews = await client.list_reviews_async(1)

    assert reviews == [ReviewLike(id="0")]
    assert isinstance(reviews[0], ReviewLike)


def _client_recording_requests(
    loop: asyncio.AbstractEventLoop | None = None,
) -> tuple[Any, list[httpx.Request]]:
    """A client built as in production, with only its network layer swapped
    for one that records each request and answers 8."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=8)

    client = get_service_client(ServiceTestClient)
    inner = cast(Any, client)
    sync_client = inner._create_sync_client()
    sync_client._transport = httpx.MockTransport(answer)
    inner._sync_clients[ServiceTest.__name__] = sync_client
    async_client = inner._create_async_client()
    async_client._transport = httpx.MockTransport(answer)
    inner._async_clients[loop] = async_client
    return client, sent


def test_an_rpc_carries_the_callers_trace(sentry_transactions):
    client, sent = _client_recording_requests()

    with tracing.start_transaction("executor.node", "Block") as transaction:
        assert client.add(5, 3) == 8

    [request] = sent
    assert request.headers["sentry-trace"].startswith(transaction.trace_id)
    assert f"sentry-trace_id={transaction.trace_id}" in request.headers["baggage"]


@pytest.mark.asyncio
async def test_an_async_rpc_carries_the_callers_trace(sentry_transactions):
    client, sent = _client_recording_requests(asyncio.get_running_loop())

    with tracing.start_transaction("executor.node", "Block") as transaction:
        assert await client.add_async(5, 3) == 8

    [request] = sent
    assert request.headers["sentry-trace"].startswith(transaction.trace_id)


def test_an_untraced_rpc_carries_no_trace(sentry_transactions):
    """Without a transaction the service starts a trace of its own rather than
    joining whatever trace the calling thread last saw."""
    client, sent = _client_recording_requests()

    assert client.add(5, 3) == 8

    [request] = sent
    assert "sentry-trace" not in request.headers
    assert "baggage" not in request.headers


async def test_an_app_service_freezes_its_heap_after_its_own_startup(mocker):
    order: list[str] = []
    mocker.patch("backend.util.service.redis_client.get_redis_async", AsyncMock())
    mocker.patch("backend.util.service.redis_client.disconnect_async", AsyncMock())
    mocker.patch(
        "backend.util.service.freeze_startup_heap", lambda: order.append("freeze")
    )
    app = _StartupRecordingService(order).build_fastapi_app()

    async with app.router.lifespan_context(app):
        pass

    assert order == ["subclass startup", "freeze"]


class _StartupRecordingService(AppService):
    def __init__(self, order: list[str]):
        super().__init__()
        self.order = order

    @classmethod
    def get_port(cls) -> int:
        return 0

    @contextlib.asynccontextmanager
    async def lifespan(self, app: FastAPI):
        async with super().lifespan(app):
            self.order.append("subclass startup")
            yield


# ============================================================================
# A client that meets a server from the previous release, during a rollout
# ============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("call_path", ["sync", "async"])
async def test_a_call_to_a_route_the_old_server_lacks_waits_for_the_new_one(
    previous_release, call_path
):
    client = get_service_client(RolloutServiceClient, request_retry=True)
    if call_path == "sync":
        call = asyncio.create_task(asyncio.to_thread(client.added_in_release))
    else:
        call = asyncio.create_task(client.added_in_release_async())
    await asyncio.sleep(1.5)
    assert not call.done()

    previous_release.stop()
    with RolloutServiceNewRelease():
        assert await asyncio.wait_for(call, timeout=60) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("call_path", ["sync", "async"])
@pytest.mark.parametrize("transport_error_at", [None, 100.0])
async def test_each_call_is_sent_again_for_300_s_from_its_first_attempt(
    fake_clock, call_path, transport_error_at
):
    """A route the server lacks is waited for, a transport error between the
    404s with it: the call has one deadline, counted from its first attempt."""
    attempts: list[float] = []
    transport_errors: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        attempts.append(fake_clock.now)
        if fake_clock.now > 1000:  # ends a wait that is never cut off
            return httpx.Response(200, json=2)
        failing = (
            transport_error_at is not None and fake_clock.now >= transport_error_at
        )
        if failing and not transport_errors:
            transport_errors.append(fake_clock.now)
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(404, json={"detail": "Not Found"})

    client = await _rollout_client_answered_by(answer)
    for _ in range(2):
        attempts.clear()
        with pytest.raises(HTTPClientError) as exc_info:
            if call_path == "sync":
                call = asyncio.to_thread(client.added_in_release)
            else:
                call = client.added_in_release_async()
            await asyncio.wait_for(call, timeout=30)

        assert exc_info.value.status_code == 404
        assert 240 <= attempts[-1] - attempts[0] < 300
    assert bool(transport_errors) == (transport_error_at is not None)


@pytest.mark.asyncio
async def test_a_not_found_raised_by_the_method_is_not_retried(
    previous_release, monkeypatch
):
    monkeypatch.setattr(service_module, "RPC_CALL_DEADLINE_SECONDS", 2)
    client = get_service_client(RolloutServiceClient, request_retry=True)

    with pytest.raises(NotFoundError, match="record-1"):
        await asyncio.wait_for(client.lookup(), timeout=30)

    assert await client.lookup_calls() == 1


@pytest.fixture
def fake_clock(monkeypatch) -> "FakeClock":
    clock = FakeClock()
    monkeypatch.setattr(service_module, "monotonic", clock.monotonic)
    monkeypatch.setattr(retry_module, "_interruptible_sleep", clock.sleep)
    monkeypatch.setattr(retry_module, "_interruptible_async_sleep", clock.async_sleep)
    return clock


class FakeClock:
    """The retries' clock and sleep, where a sleep only moves the clock on."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.now += seconds


async def _rollout_client_answered_by(
    answer: Callable[[httpx.Request], httpx.Response]
):
    client = get_service_client(RolloutServiceClient, request_retry=True)
    transport = httpx.MockTransport(answer)
    inner = cast(Any, client)
    inner._sync_clients[RolloutServiceNewRelease.__name__] = httpx.Client(
        transport=transport, base_url=inner.base_url
    )
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url
    )
    return client


@pytest.fixture
async def previous_release():
    service = RolloutServicePreviousRelease()
    service.start(background=True)
    try:
        await wait_until_service_ready(f"http://localhost:{service.get_port()}")
        yield service
    finally:
        service.stop()


class RolloutServicePreviousRelease(AppService):
    def __init__(self):
        super().__init__()
        self.lookups = 0

    @classmethod
    def get_port(cls) -> int:
        return 18996

    @expose
    def lookup(self) -> int:
        self.lookups += 1
        raise NotFoundError("record-1 not found")

    @expose
    def lookup_calls(self) -> int:
        return self.lookups


class RolloutServiceNewRelease(RolloutServicePreviousRelease):
    # Only the class's own exposed methods are served.
    lookup = RolloutServicePreviousRelease.lookup
    lookup_calls = RolloutServicePreviousRelease.lookup_calls

    @expose
    def added_in_release(self) -> int:
        return 2

    def __enter__(self):
        super().__enter__()
        get_service_client(RolloutServiceClient, request_retry=True).health_check()
        return self


class RolloutServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return RolloutServiceNewRelease

    added_in_release = RolloutServiceNewRelease.added_in_release
    added_in_release_async = endpoint_to_async(
        RolloutServiceNewRelease.added_in_release
    )
    lookup = endpoint_to_async(RolloutServicePreviousRelease.lookup)
    lookup_calls = endpoint_to_async(RolloutServicePreviousRelease.lookup_calls)


class _RefusedOnPurpose(Exception):
    """A deliberate error defined outside ``backend/util/exceptions.py``."""


class _NotReadyYet(RuntimeError):
    """A condition that may pass, of a class the server doesn't answer "ask
    again" (`service_module.ASKED_AGAIN_ERRORS`)."""


class _RefusedWithFields(Exception):
    def __init__(self, kind: str, item_id: str):
        super().__init__(f"{kind} {item_id} unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, expected",
    [
        (_RefusedOnPurpose("not yours"), _RefusedOnPurpose),
        (ExpertLimitExceededError(3), ExpertLimitExceededError),
        (_RefusedWithFields("skill", "s-1"), HTTPServerError),
        (_NotReadyYet("still processing"), _NotReadyYet),
        (RuntimeError("engine restarting"), RuntimeError),
        (TimeoutError("query timed out"), TimeoutError),
        (DatabaseError("connection reset"), DatabaseError),
        (MissingConfigError("no key set"), MissingConfigError),
        (OrganizationBusyError(), OrganizationBusyError),
        (ValueError("bad input"), ValueError),
    ],
)
async def test_an_answer_is_sent_once_whatever_its_error(fake_clock, error, expected):
    """A method's error, answered 500, 4xx, or 503 without "ask again", is
    the call's answer: sending the call again would get it again, or repeat
    what the method did. The client reads no error class, so not even one
    that may pass (`RuntimeError`, `TimeoutError`, `DatabaseError`) sends the
    call again."""
    assert await _attempts_until_raised(_answer_raised(error), expected) == 1


_ASKED_AGAIN_EXAMPLES = [
    DatabaseConnectionError(
        {"user_facing_error": {"error_code": "P1017", "message": "connection lost"}}
    ),
    ScopeLocksBusyError("held"),
    shared_errors.RedisError("cache out of reach"),
    WebhookSetupUnavailableError("setup lock busy"),
    shared_errors.ExpertHireUnavailableError("e-1"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", _ASKED_AGAIN_EXAMPLES, ids=lambda error: type(error).__name__
)
async def test_a_condition_that_passes_is_answered_ask_again_and_sent_again(
    fake_clock, error
):
    """The server answers a condition that passes, such as a lost database
    connection or a lock a change holds, with a 503 marked "ask again", and
    the client sends the call again until it is answered."""
    asked_again = _answer_raised(error)
    assert asked_again().status_code == 503
    assert asked_again().headers[service_module.ASK_AGAIN_HEADER] == "1"

    answers = [asked_again, asked_again, lambda _request: httpx.Response(200, json=7)]

    assert await _attempts_until_answered(answers) == 3


def test_every_condition_answered_ask_again_is_shown_sent_again():
    assert {type(error) for error in _ASKED_AGAIN_EXAMPLES} == set(
        service_module.ASKED_AGAIN_ERRORS
    )


# The status a server on the release before this one answers each of those
# conditions with: 503 for the two it had a handler for, and its catch-all 500
# for the rest.
_PREVIOUS_RELEASE_STATUS: dict[type[Exception], int] = {
    DatabaseConnectionError: 503,
    ScopeLocksBusyError: 503,
    shared_errors.RedisError: 500,
    WebhookSetupUnavailableError: 500,
    shared_errors.ExpertHireUnavailableError: 500,
}


def test_every_condition_answered_ask_again_has_its_previous_release_status():
    assert set(_PREVIOUS_RELEASE_STATUS) == set(service_module.ASKED_AGAIN_ERRORS)


def _as_the_previous_release_answers(error: Exception) -> Callable[..., httpx.Response]:
    """*error*'s answer as a server on the release before this one gives it:
    the same body, the status that release gave the error
    (`_PREVIOUS_RELEASE_STATUS`), and no "ask again" (`ASK_AGAIN_HEADER`)."""
    answer = _answer_raised(error)
    status = _PREVIOUS_RELEASE_STATUS[type(error)]

    def previous(*_request: httpx.Request) -> httpx.Response:
        given = answer()
        headers = {
            name: value
            for name, value in given.headers.items()
            if name.lower() != service_module.ASK_AGAIN_HEADER.lower()
        }
        return httpx.Response(status, headers=headers, content=given.content)

    return previous


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", _ASKED_AGAIN_EXAMPLES, ids=lambda error: type(error).__name__
)
async def test_a_condition_a_previous_release_answered_without_ask_again_is_sent_again(
    fake_clock, error
):
    """Mid-rollout, a server on the release before this one answers a
    condition that passes without "ask again", 503 for a lost database
    connection or held locks and 500 for the rest: the client sends the call
    again all the same (`RESEND_UNMARKED_ASK_AGAIN_ERRORS`), so services and
    their callers deploy in any order."""
    previous = _as_the_previous_release_answers(error)
    assert previous().status_code == _PREVIOUS_RELEASE_STATUS[type(error)]
    assert service_module.ASK_AGAIN_HEADER not in previous().headers

    answers = [previous, previous, lambda _request: httpx.Response(200, json=7)]

    assert await _attempts_until_answered(answers) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", _ASKED_AGAIN_EXAMPLES, ids=lambda error: type(error).__name__
)
async def test_once_the_rollout_is_over_an_answer_without_ask_again_is_final(
    fake_clock, monkeypatch, error
):
    """With the rollout's fallback taken out, a 500 or 503 without "ask
    again" is the call's answer, whatever its error."""
    monkeypatch.setattr(service_module, "RESEND_UNMARKED_ASK_AGAIN_ERRORS", False)
    previous = _as_the_previous_release_answers(error)

    assert await _attempts_until_raised(previous, type(error)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lost",
    [httpx.ConnectError, httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError],
)
async def test_a_lost_answer_is_sent_again(fake_clock, lost):
    """A request that never reached the server, or whose answer never came
    back, has no answer yet: the client sends it again."""

    def lost_answer(request: httpx.Request) -> httpx.Response:
        raise lost("no answer", request=request)

    answers = [lost_answer, lost_answer, lambda _request: httpx.Response(200, json=7)]

    assert await _attempts_until_answered(answers) == 3


@pytest.mark.asyncio
async def test_a_call_is_sent_again_until_its_deadline_however_many_attempts(
    fake_clock, monkeypatch
):
    """A condition that doesn't pass fails the call five minutes after its
    first attempt (`RPC_CALL_DEADLINE_SECONDS`), however many attempts fit in
    them: the number that bounded a call before (`api_comm_retry`, here five)
    bounds it no more."""
    monkeypatch.setattr(service_module, "api_comm_retry", 5)
    attempts: list[float] = []
    asked_again = _answer_raised(shared_errors.RedisError("cache out of reach"))

    def answer(request: httpx.Request) -> httpx.Response:
        attempts.append(fake_clock.now)
        if fake_clock.now > 1000:  # ends a wait that is never cut off
            return httpx.Response(200, json=7)
        return asked_again()

    client = await _rollout_client_answered_by(answer)
    try:
        with pytest.raises(shared_errors.RedisError):
            await asyncio.wait_for(client.lookup(), timeout=30)
    finally:
        await client.aclose()

    assert len(attempts) > 5
    assert 240 <= attempts[-1] - attempts[0] < 300


@pytest.mark.asyncio
async def test_a_call_that_gives_up_is_logged_and_alerted_once_per_method(
    fake_clock, alerts, caplog
):
    """A call that runs out of its five minutes is logged as an error with
    its service, method, attempts and time taken, and alerted once for its
    service and method within the alert's rate limit: two calls to one
    method and one to another make three errors and two alerts."""
    asked_again = _answer_raised(shared_errors.RedisError("cache out of reach"))
    client = await _rollout_client_answered_by(lambda _request: asked_again())
    try:
        with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
            for call in (client.lookup, client.lookup, client.lookup_calls):
                with pytest.raises(shared_errors.RedisError):
                    await asyncio.wait_for(call(), timeout=30)
    finally:
        await client.aclose()

    reports = [_gave_up_report(record) for record in caplog.records]
    assert [report["call"] for report in reports if report] == [
        "RolloutServiceNewRelease.lookup",
        "RolloutServiceNewRelease.lookup",
        "RolloutServiceNewRelease.lookup_calls",
    ]
    for report in filter(None, reports):
        assert (report["limit"], report["level"]) == ("deadline", "ERROR")
        assert int(report["attempts"]) > 5
        assert 240 <= int(report["seconds"]) < 300
        assert report["error"] == "RedisError: cache out of reach"
    assert [alert.splitlines()[0] for alert in alerts] == [
        "🚨 CRITICAL: Service call gave up: RolloutServiceNewRelease.lookup",
        "🚨 CRITICAL: Service call gave up: RolloutServiceNewRelease.lookup_calls",
    ]


@pytest.mark.asyncio
async def test_a_call_stopped_at_its_busy_limit_is_a_warning_and_an_answer_is_not(
    fake_clock, alerts, caplog
):
    """Busy answers that use up their three tries end the call while its
    deadline still allowed more: logged as giving up, as a warning, and not
    alerted, since a few busy answers are one organization's contention. A
    method's own error is its answer, not a call that gave up."""
    busy = _answer_raised(ScopeLocksBusyError("held"))
    a_bug = _answer_raised(RuntimeError("a bug"))
    client = await _rollout_client_answered_by(
        lambda request: busy() if request.url.path == "/lookup" else a_bug()
    )
    try:
        with caplog.at_level(logging.WARNING, logger=service_module.logger.name):
            with pytest.raises(ScopeLocksBusyError):
                await asyncio.wait_for(client.lookup(), timeout=30)
            with pytest.raises(RuntimeError, match="a bug"):
                await asyncio.wait_for(client.lookup_calls(), timeout=30)
    finally:
        await client.aclose()

    reports = [r for r in map(_gave_up_report, caplog.records) if r]
    assert [(r["call"], r["limit"], r["attempts"], r["level"]) for r in reports] == [
        ("RolloutServiceNewRelease.lookup", "busy limit", "3", "WARNING")
    ]
    assert alerts == []


def test_tests_post_no_alert_for_a_call_that_gives_up():
    """Every test runs with the given-up alert replaced and the alerts' rate
    limit fresh (`backend.conftest.no_given_up_alerts`): a call that gives up
    in one starts no thread, makes no notification call and leaves no limit
    for the next."""
    assert (
        service_module._send_critical_alert
        is not retry_module.send_critical_alert_in_background
    )
    assert retry_module._alert_rate_limiter == {}


def _given_up(
    error: Exception, *, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    """Report a call that gave up at its deadline, made with *args* and
    *kwargs*, its last error *error* (`service_module._report_given_up`)."""
    state = Mock(args=args, kwargs=kwargs, attempt_number=9)
    state.outcome.exception.return_value = error
    service_module._report_given_up(
        "RolloutService",
        service_module._CallDeadline(),
        service_module._ScopeLocksBusyAttempts(),
        state,
    )


def test_a_call_that_gave_up_is_named_by_its_method_however_it_was_passed(
    alerts, caplog
):
    """The method's name comes from the call's arguments, given in order or
    by name."""
    with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
        _given_up(RuntimeError("down"), args=(object(), "lookup"), kwargs={})
        _given_up(
            RuntimeError("down"), args=(object(),), kwargs={"method_name": "lookup"}
        )

    assert [r["call"] for r in map(_gave_up_report, caplog.records) if r] == [
        "RolloutService.lookup",
        "RolloutService.lookup",
    ]


def test_a_given_up_alert_shows_only_the_start_of_its_error(alerts):
    """The alert names the error's first 100 characters, so a long one can't
    take it past what the alert channel accepts."""
    _given_up(shared_errors.RedisError("x" * 500), args=(object(), "lookup"), kwargs={})

    [alert] = alerts
    assert f"Last error: RedisError: {'x' * 100}\n" in alert


@pytest.mark.asyncio
async def test_retries_stopped_for_shutdown_are_not_reported(
    fake_clock, alerts, caplog, monkeypatch
):
    """A process told to stop ends its calls' retries at once: the call
    raises its error, and nothing is logged or alerted as giving up."""
    told_to_stop = threading.Event()
    told_to_stop.set()
    monkeypatch.setattr(retry_module, "_shutdown_event", told_to_stop)
    asked_again = _answer_raised(shared_errors.RedisError("cache out of reach"))
    sent = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        return asked_again()

    client = await _rollout_client_answered_by(answer)
    try:
        with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
            with pytest.raises(shared_errors.RedisError):
                await asyncio.wait_for(client.lookup(), timeout=30)
    finally:
        await client.aclose()

    assert sent == 1
    assert [r for r in map(_gave_up_report, caplog.records) if r] == []
    assert alerts == []


@pytest.fixture
def alerts(monkeypatch) -> list[str]:
    """The critical alerts calls that gave up send, each one's message, with
    the alerts' rate limit fresh for the test."""
    sent: list[str] = []
    monkeypatch.setattr(retry_module, "_alert_rate_limiter", {})
    monkeypatch.setattr(service_module, "_send_critical_alert", sent.append)
    return sent


def _gave_up_report(record: logging.LogRecord) -> dict[str, str] | None:
    """The parts of a "gave up" log, its level among them, or None for any
    other record."""
    found = re.fullmatch(
        r"(?P<call>\S+) gave up at its (?P<limit>deadline|busy limit) after "
        r"(?P<attempts>\d+) attempts in (?P<seconds>\d+) s: (?P<error>.*)",
        record.getMessage(),
    )
    if found is None:
        return None
    return {**found.groupdict(), "level": record.levelname}


@pytest.mark.asyncio
async def test_a_forged_error_class_imports_nothing_and_is_sent_once(fake_clock):
    unloaded = "backend.util.service_unloaded_error_test_support"
    assert unloaded not in sys.modules
    forged = {"type": "Refusal", "module": unloaded, "args": ["no"]}

    attempts = await _attempts_until_raised(
        lambda: httpx.Response(500, json=forged), HTTPServerError
    )

    assert attempts == 1
    assert unloaded not in sys.modules


@pytest.mark.asyncio
async def test_a_method_error_answered_404_is_not_a_missing_route(fake_clock):
    unknown = {"type": "Gone", "module": "backend.t803_never_loaded", "args": []}

    attempts = await _attempts_until_raised(
        lambda: httpx.Response(404, json=unknown), HTTPClientError
    )

    assert attempts == 1


def _answer_raised(error: Exception) -> Callable[..., httpx.Response]:
    """The answer, its status, headers and body, that a service's own error
    handlers (`AppService._register_exception_handlers`) give for *error*,
    raised by a method; made with or without the request it answers."""
    app = FastAPI()
    AppService._register_exception_handlers(app)

    @app.post("/lookup")
    def lookup() -> None:
        raise error

    with contextlib.closing(TestClient(app, raise_server_exceptions=False)) as raw:
        answer = raw.post("/lookup")
    return lambda *_request: httpx.Response(
        answer.status_code, headers=answer.headers, content=answer.content
    )


async def _attempts_until_raised(
    answer: Callable[[], httpx.Response], expected: type[BaseException]
) -> int:
    attempts = 0

    def count(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return answer()

    client = await _rollout_client_answered_by(count)
    try:
        with pytest.raises(expected):
            await asyncio.wait_for(client.lookup(), timeout=30)
    finally:
        await client.aclose()
    return attempts


async def _attempts_until_answered(
    answers: list[Callable[[httpx.Request], httpx.Response]],
) -> int:
    """How many attempts a call takes to be answered 7, each answered by the
    next of *answers*."""
    attempts = 0

    def count(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return answers[attempts - 1](request)

    client = await _rollout_client_answered_by(count)
    try:
        assert await asyncio.wait_for(client.lookup(), timeout=30) == 7
    finally:
        await client.aclose()
    return attempts


# Every class in util/exceptions.py, by how its service answers it: "ask
# again", which a retrying client does, or with the error as the call's answer.
# A new class fails the test below until its author decides which it is.
_ASKED_AGAIN_SHARED_ERRORS = {
    "ExpertHireUnavailableError",
    "RedisError",
    # A lock a call outside a request waited out: the change holding it ends.
    "ScopeLocksBusyError",
    "WebhookSetupUnavailableError",
}
_ANSWERED_SHARED_ERRORS = {
    "BlockDisabledError",
    "BlockError",
    "BlockExecutionError",
    "BlockInputError",
    "BlockOutputError",
    "BlockUnknownError",
    "ConflictError",
    "CredentialsExpiredError",
    # A query that failed, a timeout among them: sent again, it could fail
    # again or repeat what it did. A lost connection is answered "ask again"
    # (`DatabaseConnectionError`, outside this module).
    "DatabaseError",
    "DuplicateChatMessageError",
    "EmailUndeliverableError",
    "ExpertLimitExceededError",
    "ExpertNotFoundError",
    "ExpertPrivateTenancyNotFoundError",
    "ExpertRunPausedError",
    "ExpertTemplateNotFoundError",
    "ExpertWriteNotReadableError",
    "GraphActivationError",
    "GraphInUseError",
    "GraphNotAccessibleError",
    "GraphNotFoundError",
    "GraphNotInLibraryError",
    "GraphValidationError",
    "InsufficientBalanceError",
    "InvalidInputError",
    "LinkAlreadyExistsError",
    "LinkFlowMismatchError",
    "LinkTokenExpiredError",
    "MissingConfigError",
    "ModerationError",
    "NeedConfirmation",
    "NotAuthorizedError",
    "NotFoundError",
    # A change that waited out its locks: the person who made it is told to
    # try again; nothing was changed.
    "OrganizationBusyError",
    # A platform link's check got no answer: the bot tells the user to try
    # again; resending would repeat the whole call, a turn's start with it.
    "PlatformLinkUnconfirmedError",
    "PreconditionFailed",
    "RaisedExpertLifetimeLimitExceededError",
    # A removal that couldn't give the membership back: the person who made
    # it is sent to support, since asking again can't finish it.
    "RemovalUnfinishedError",
    # A request refused at admission: its caller is told to come back, not
    # retried by the client.
    "RequestSlotUnavailableError",
    "RoutineChangingError",
    "RoutineNotFoundError",
    "RoutineUnansweredAsksError",
    # The scheduler's refusal of a schedule's creator: its message is
    # written for the person who asked for the schedule.
    "ScheduleCreatorAccessRevoked",
    "ScheduleLimitError",
    "SchedulerUnavailableError",
    "SharedCredentialsRefusedError",
    "SubGraphsTooLargeError",
    "UserBannedError",
    "UserPaywalledError",
    "WebhookRegistrationError",
}


def test_every_shared_error_is_classed_as_asked_again_or_answered():
    defined = {
        name: cls
        for name, cls in inspect.getmembers(shared_errors, inspect.isclass)
        if issubclass(cls, BaseException) and cls.__module__ == shared_errors.__name__
    }

    assert set(defined) == _ASKED_AGAIN_SHARED_ERRORS | _ANSWERED_SHARED_ERRORS
    asked_again = {
        name
        for name, cls in defined.items()
        if issubclass(cls, service_module.ASKED_AGAIN_ERRORS)
    }
    assert asked_again == _ASKED_AGAIN_SHARED_ERRORS
