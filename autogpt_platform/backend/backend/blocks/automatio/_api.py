from typing import Any

from backend.sdk import APIKeyCredentials, Requests
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPClientError

BASE_URL = "https://automatio.ai/api/v1/tools"


async def call_tool(
    credentials: APIKeyCredentials, tool: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Call one Automatio tool and return the `data` object of its reply."""
    headers = {"Authorization": f"Bearer {credentials.api_key.get_secret_value()}"}
    try:
        response = await Requests().post(
            f"{BASE_URL}/{tool}", headers=headers, json=payload
        )
    except HTTPClientError as error:
        raise BlockExecutionError(
            message=f"Automatio refused the request: {error}",
            block_name="Automatio",
            block_id=tool,
        ) from error

    body = response.json()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict) or body.get("success") is False:
        reason = body.get("error") if isinstance(body, dict) else None
        raise BlockExecutionError(
            message=f"Automatio could not do this: {reason or 'unexpected reply'}",
            block_name="Automatio",
            block_id=tool,
        )
    return data
