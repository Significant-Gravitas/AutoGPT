"""Comprehensive tests for HTTP block with HostScopedCredentials functionality."""

from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks.http import (
    HttpCredentials,
    HttpMethod,
    SendAuthenticatedWebRequestBlock,
    SendWebRequestBlock,
)
from backend.data.execution import ExecutionContext
from backend.data.model import HostScopedCredentials
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.util.exceptions import BlockInputError
from backend.util.file import MediaFileType
from backend.util.request import Response
from backend.util.type import MAX_JSON_VALUES


def make_test_context(
    graph_exec_id: str = "test-exec-id",
    user_id: str = "test-user-id",
) -> ExecutionContext:
    """Helper to create test ExecutionContext."""
    return ExecutionContext(
        user_id=user_id,
        graph_exec_id=graph_exec_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/problem+json; charset=utf-8",
        " APPLICATION/PROBLEM+JSON ; charset=utf-8",
        "application/json; charset=utf-8",
        "application/vnd.api+json",
    ],
)
@patch("backend.blocks.http.Requests")
async def test_http_block_parses_structured_json_response(
    mock_requests_class,
    content_type,
):
    response = MagicMock(spec=Response)
    response.status = 400
    response.headers = {"content-type": content_type}
    response.json.return_value = {
        "type": "https://example.com/problems/invalid-request",
        "title": "Invalid request",
    }
    response.text.return_value = (
        '{"type":"https://example.com/problems/invalid-request",'
        '"title":"Invalid request"}'
    )
    response.content = response.text.return_value.encode()
    mock_requests = AsyncMock()
    mock_requests.request.return_value = response
    mock_requests_class.return_value = mock_requests

    outputs = [
        output
        async for output in SendWebRequestBlock().run(
            SendWebRequestBlock.Input(
                url="https://api.example.com/data",
                method=HttpMethod.GET,
            ),
            execution_context=make_test_context(),
        )
    ]

    assert outputs == [
        (
            "client_error",
            {
                "type": "https://example.com/problems/invalid-request",
                "title": "Invalid request",
            },
        )
    ]
    response.json.assert_called_once_with()
    response.text.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type,status,method,body,expected,output_name",
    [
        ("application/problem+json", 502, HttpMethod.GET, b"", "", "server_error"),
        (
            "application/problem+json",
            502,
            HttpMethod.GET,
            b"<html>Unavailable</html>",
            "<html>Unavailable</html>",
            "server_error",
        ),
        (
            "application/json",
            400,
            HttpMethod.GET,
            b"invalid",
            "invalid",
            "client_error",
        ),
        ("application/problem+json", 200, HttpMethod.HEAD, b"", None, "response"),
        ("application/json", 204, HttpMethod.GET, b"", None, "response"),
        ("text/plain", 204, HttpMethod.GET, b"", None, "response"),
        ("application/json", 205, HttpMethod.GET, b"", None, "response"),
        ("text/plain", 200, HttpMethod.GET, b'{"ok":true}', '{"ok":true}', "response"),
        (
            "text/html",
            400,
            HttpMethod.GET,
            b"<html>Error</html>",
            "<html>Error</html>",
            "client_error",
        ),
        ("", 200, HttpMethod.GET, b'{"ok":true}', '{"ok":true}', "response"),
        ("application/xml", 200, HttpMethod.GET, b"<ok/>", "<ok/>", "response"),
        (
            "application/jsonl",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            '{"ok":true}',
            "response",
        ),
        (
            "application/json-seq",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            '{"ok":true}',
            "response",
        ),
        (
            "application/x-ndjson",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            '{"ok":true}',
            "response",
        ),
        (
            "application/json5",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            '{"ok":true}',
            "response",
        ),
        (
            "problem+json",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            '{"ok":true}',
            "response",
        ),
        (
            " APPLICATION/VND.API+JSON ; charset=utf-8",
            200,
            HttpMethod.GET,
            b'{"ok":true}',
            {"ok": True},
            "response",
        ),
        ("application/json", 200, HttpMethod.GET, b"null", None, "response"),
        ("application/json", 200, HttpMethod.GET, b"[1,2]", [1, 2], "response"),
    ],
)
@patch("backend.blocks.http.Requests")
async def test_http_response_body_contract(
    mock_requests_class,
    content_type,
    status,
    method,
    body,
    expected,
    output_name,
):
    raw_response = MagicMock()
    raw_response.status = status
    raw_response.headers = {"content-type": content_type}
    response = Response(
        response=raw_response,
        url="https://api.example.com/data",
        body=body,
    )
    mock_requests = AsyncMock()
    mock_requests.request.return_value = response
    mock_requests_class.return_value = mock_requests

    outputs = [
        output
        async for output in SendWebRequestBlock().run(
            SendWebRequestBlock.Input(url=response.url, method=method),
            execution_context=make_test_context(),
        )
    ]

    assert outputs == [(output_name, expected)]


@pytest.mark.asyncio
@patch("backend.blocks.http.Requests")
async def test_http_block_parses_json_only_within_the_value_limit(
    mock_requests_class,
):
    def response_of(values: int) -> Response:
        raw_response = MagicMock(
            status=200, headers={"content-type": "application/json"}
        )
        body = b"[" + b",".join([b"0"] * values) + b"]"
        return Response(response=raw_response, url="https://api.example.com", body=body)

    async def outputs(response: Response) -> list:
        mock_requests_class.return_value = AsyncMock(
            request=AsyncMock(return_value=response)
        )
        block = SendWebRequestBlock()
        input_data = SendWebRequestBlock.Input(url=response.url, method=HttpMethod.GET)
        return [
            o
            async for o in block.run(input_data, execution_context=make_test_context())
        ]

    assert await outputs(response_of(MAX_JSON_VALUES - 1)) == [
        ("response", [0] * (MAX_JSON_VALUES - 1))
    ]
    with (
        patch("backend.util.request.loads") as loads,
        pytest.raises(ValueError, match="more than 500,000 values"),
    ):
        await outputs(response_of(MAX_JSON_VALUES))
    loads.assert_not_called()


@pytest.mark.asyncio
async def test_prepare_files_limits_total_size(tmp_path):
    (tmp_path / "pad.bin").write_bytes(b"x" * 40)

    with (
        patch(
            "backend.blocks.http.store_media_file",
            new=AsyncMock(return_value="pad.bin"),
        ) as mock_store,
        patch(
            "backend.blocks.http.get_exec_file_path",
            side_effect=lambda _, path: str(tmp_path / path),
        ),
        patch("backend.util.file.MAX_TOTAL_FILE_SIZE_BYTES", 100),
    ):
        payload = await SendWebRequestBlock._prepare_files(
            make_test_context(), "file", [MediaFileType("pad.bin")] * 2
        )
        assert [handle.getvalue() for _, (_, handle, _) in payload] == [b"x" * 40] * 2

        mock_store.reset_mock()
        with pytest.raises(ValueError, match="Files too large"):
            await SendWebRequestBlock._prepare_files(
                make_test_context(), "file", [MediaFileType("pad.bin")] * 50
            )
        assert mock_store.await_count == 3


class TestHttpBlockWithHostScopedCredentials:
    """Test suite for HTTP block integration with HostScopedCredentials."""

    @pytest.fixture
    def http_block(self):
        """Create an HTTP block instance."""
        return SendAuthenticatedWebRequestBlock()

    @pytest.fixture
    def mock_response(self):
        """Mock a successful HTTP response."""
        response = MagicMock(spec=Response)
        response.status = 200
        response.headers = {"content-type": "application/json"}
        response.json.return_value = {"success": True, "data": "test"}
        response.content = b'{"success": true, "data": "test"}'
        return response

    @pytest.fixture
    def exact_match_credentials(self):
        """Create host-scoped credentials for exact domain matching."""
        return HostScopedCredentials(
            provider="http",
            host="api.example.com",
            headers={
                "Authorization": SecretStr("Bearer exact-match-token"),
                "X-API-Key": SecretStr("api-key-123"),
            },
            title="Exact Match API Credentials",
        )

    @pytest.fixture
    def wildcard_credentials(self):
        """Create host-scoped credentials with wildcard pattern."""
        return HostScopedCredentials(
            provider="http",
            host="*.github.com",
            headers={
                "Authorization": SecretStr("token ghp_wildcard123"),
            },
            title="GitHub Wildcard Credentials",
        )

    @pytest.fixture
    def non_matching_credentials(self):
        """Create credentials that don't match test URLs."""
        return HostScopedCredentials(
            provider="http",
            host="different.api.com",
            headers={
                "Authorization": SecretStr("Bearer non-matching-token"),
            },
            title="Non-matching Credentials",
        )

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_http_block_with_exact_host_match(
        self,
        mock_requests_class,
        http_block,
        exact_match_credentials,
        mock_response,
    ):
        """Test HTTP block with exact host matching credentials."""
        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Prepare input data
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.example.com/data",
            method=HttpMethod.GET,
            headers={"User-Agent": "test-agent"},
            credentials=cast(
                HttpCredentials,
                {
                    "id": exact_match_credentials.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": exact_match_credentials.title,
                },
            ),
        )

        # Execute with credentials provided by execution manager
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=exact_match_credentials,
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify request headers include both credential and user headers
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {
            "Authorization": "Bearer exact-match-token",
            "X-API-Key": "api-key-123",
            "User-Agent": "test-agent",
        }
        assert call_args.kwargs["headers"] == expected_headers
        # The credential's header names, so a cross-origin redirect drops them.
        assert mock_requests_class.call_args.kwargs["sensitive_headers"] == set(
            exact_match_credentials.headers
        )

        # Verify response handling
        assert len(result) == 1
        assert result[0][0] == "response"
        assert result[0][1] == {"success": True, "data": "test"}

    @pytest.mark.parametrize(
        "url", ["http://api.example.com/data", "api.example.com/data"]
    )
    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_a_teams_expert_sends_no_connection_over_plain_http(
        self,
        mock_requests_class,
        http_block,
        exact_match_credentials,
        mock_response,
        url,
    ):
        """Everybody else's workflows go on as before."""
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url=url,
            credentials=cast(
                HttpCredentials,
                {
                    "id": exact_match_credentials.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": exact_match_credentials.title,
                },
            ),
        )

        async def send():
            async for _ in http_block.run(
                input_data,
                credentials=exact_match_credentials,
                execution_context=make_test_context(),
            ):
                pass

        expert = TeamExpertActor(
            expert_id="expert", organization_id="org", team_id="team", user_id="member"
        )
        with acting_as(expert), pytest.raises(BlockInputError, match="https"):
            await send()
        mock_requests.request.assert_not_called()
        await send()
        mock_requests.request.assert_called_once()

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_http_block_with_wildcard_host_match(
        self,
        mock_requests_class,
        http_block,
        wildcard_credentials,
        mock_response,
    ):
        """Test HTTP block with wildcard host pattern matching."""
        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Test with subdomain that should match *.github.com
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.github.com/user",
            method=HttpMethod.GET,
            headers={},
            credentials=cast(
                HttpCredentials,
                {
                    "id": wildcard_credentials.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": wildcard_credentials.title,
                },
            ),
        )

        # Execute with wildcard credentials
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=wildcard_credentials,
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify wildcard matching works
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {"Authorization": "token ghp_wildcard123"}
        assert call_args.kwargs["headers"] == expected_headers

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_http_block_with_non_matching_credentials(
        self,
        mock_requests_class,
        http_block,
        non_matching_credentials,
        mock_response,
    ):
        """Test HTTP block when credentials don't match the target URL."""
        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Test with URL that doesn't match the credentials
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.example.com/data",
            method=HttpMethod.GET,
            headers={"User-Agent": "test-agent"},
            credentials=cast(
                HttpCredentials,
                {
                    "id": non_matching_credentials.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": non_matching_credentials.title,
                },
            ),
        )

        # Execute with non-matching credentials
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=non_matching_credentials,
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify only user headers are included (no credential headers)
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {"User-Agent": "test-agent"}
        assert call_args.kwargs["headers"] == expected_headers

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_user_headers_override_credential_headers(
        self,
        mock_requests_class,
        http_block,
        exact_match_credentials,
        mock_response,
    ):
        """Test that user-provided headers take precedence over credential headers."""
        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Test with user header that conflicts with credential header
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.example.com/data",
            method=HttpMethod.POST,
            headers={
                "Authorization": "Bearer user-override-token",  # Should override
                "Content-Type": "application/json",  # Additional user header
            },
            credentials=cast(
                HttpCredentials,
                {
                    "id": exact_match_credentials.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": exact_match_credentials.title,
                },
            ),
        )

        # Execute with conflicting headers
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=exact_match_credentials,
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify user headers take precedence
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {
            "X-API-Key": "api-key-123",  # From credentials
            "Authorization": "Bearer user-override-token",  # User override
            "Content-Type": "application/json",  # User header
        }
        assert call_args.kwargs["headers"] == expected_headers

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_auto_discovered_credentials_flow(
        self,
        mock_requests_class,
        http_block,
        mock_response,
    ):
        """Test the auto-discovery flow where execution manager provides matching credentials."""
        # Create auto-discovered credentials
        auto_discovered_creds = HostScopedCredentials(
            provider="http",
            host="*.example.com",
            headers={
                "Authorization": SecretStr("Bearer auto-discovered-token"),
            },
            title="Auto-discovered Credentials",
        )

        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Test with empty credentials field (triggers auto-discovery)
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.example.com/data",
            method=HttpMethod.GET,
            headers={},
            credentials=cast(
                HttpCredentials,
                {
                    "id": "",  # Empty ID triggers auto-discovery in execution manager
                    "provider": "http",
                    "type": "host_scoped",
                    "title": "",
                },
            ),
        )

        # Execute with auto-discovered credentials provided by execution manager
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=auto_discovered_creds,  # Execution manager found these
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify auto-discovered credentials were applied
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {"Authorization": "Bearer auto-discovered-token"}
        assert call_args.kwargs["headers"] == expected_headers

        # Verify response handling
        assert len(result) == 1
        assert result[0][0] == "response"
        assert result[0][1] == {"success": True, "data": "test"}

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_multiple_header_credentials(
        self,
        mock_requests_class,
        http_block,
        mock_response,
    ):
        """Test credentials with multiple headers are all applied."""
        # Create credentials with multiple headers
        multi_header_creds = HostScopedCredentials(
            provider="http",
            host="api.example.com",
            headers={
                "Authorization": SecretStr("Bearer multi-token"),
                "X-API-Key": SecretStr("api-key-456"),
                "X-Client-ID": SecretStr("client-789"),
                "X-Custom-Header": SecretStr("custom-value"),
            },
            title="Multi-Header Credentials",
        )

        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        # Test with credentials containing multiple headers
        input_data = SendAuthenticatedWebRequestBlock.Input(
            url="https://api.example.com/data",
            method=HttpMethod.GET,
            headers={"User-Agent": "test-agent"},
            credentials=cast(
                HttpCredentials,
                {
                    "id": multi_header_creds.id,
                    "provider": "http",
                    "type": "host_scoped",
                    "title": multi_header_creds.title,
                },
            ),
        )

        # Execute with multi-header credentials
        result = []
        async for output_name, output_data in http_block.run(
            input_data,
            credentials=multi_header_creds,
            execution_context=make_test_context(),
        ):
            result.append((output_name, output_data))

        # Verify all headers are included
        mock_requests.request.assert_called_once()
        call_args = mock_requests.request.call_args
        expected_headers = {
            "Authorization": "Bearer multi-token",
            "X-API-Key": "api-key-456",
            "X-Client-ID": "client-789",
            "X-Custom-Header": "custom-value",
            "User-Agent": "test-agent",
        }
        assert call_args.kwargs["headers"] == expected_headers

    @pytest.mark.asyncio
    @patch("backend.blocks.http.Requests")
    async def test_credentials_with_complex_url_patterns(
        self,
        mock_requests_class,
        http_block,
        mock_response,
    ):
        """Test credentials matching various URL patterns."""
        # Test cases for different URL patterns
        test_cases = [
            {
                "host_pattern": "api.example.com",
                "test_url": "https://api.example.com/v1/users",
                "should_match": True,
            },
            {
                "host_pattern": "*.example.com",
                "test_url": "https://api.example.com/v1/users",
                "should_match": True,
            },
            {
                "host_pattern": "*.example.com",
                "test_url": "https://subdomain.example.com/data",
                "should_match": True,
            },
            {
                "host_pattern": "api.example.com",
                "test_url": "https://api.different.com/data",
                "should_match": False,
            },
        ]

        # Setup mocks
        mock_requests = AsyncMock()
        mock_requests.request.return_value = mock_response
        mock_requests_class.return_value = mock_requests

        for case in test_cases:
            # Reset mock for each test case
            mock_requests.reset_mock()

            # Create credentials for this test case
            test_creds = HostScopedCredentials(
                provider="http",
                host=case["host_pattern"],
                headers={
                    "Authorization": SecretStr(f"Bearer {case['host_pattern']}-token"),
                },
                title=f"Credentials for {case['host_pattern']}",
            )

            input_data = SendAuthenticatedWebRequestBlock.Input(
                url=case["test_url"],
                method=HttpMethod.GET,
                headers={"User-Agent": "test-agent"},
                credentials=cast(
                    HttpCredentials,
                    {
                        "id": test_creds.id,
                        "provider": "http",
                        "type": "host_scoped",
                        "title": test_creds.title,
                    },
                ),
            )

            # Execute with test credentials
            result = []
            async for output_name, output_data in http_block.run(
                input_data,
                credentials=test_creds,
                execution_context=make_test_context(),
            ):
                result.append((output_name, output_data))

            # Verify headers based on whether pattern should match
            mock_requests.request.assert_called_once()
            call_args = mock_requests.request.call_args
            headers = call_args.kwargs["headers"]

            if case["should_match"]:
                # Should include both user and credential headers
                expected_auth = f"Bearer {case['host_pattern']}-token"
                assert headers["Authorization"] == expected_auth
                assert headers["User-Agent"] == "test-agent"
            else:
                # Should only include user headers
                assert "Authorization" not in headers
                assert headers["User-Agent"] == "test-agent"
