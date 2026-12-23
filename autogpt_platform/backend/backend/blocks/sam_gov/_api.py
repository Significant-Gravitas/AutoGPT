"""Shared provider and HTTP client for the SAM.gov public APIs.

References:
https://open.gsa.gov/api/get-opportunities-public-api/
https://open.gsa.gov/api/entity-api/
"""

from typing import TypeVar

from aiohttp import ClientError
from pydantic import BaseModel, ValidationError

from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockSchemaInput,
    CredentialsMetaInput,
    ProviderBuilder,
    Requests,
)
from backend.util.request import Response, ResponseTooLargeError

API_URL = "https://api.sam.gov"

# SAM.gov limits each key to a small number of requests per day (10 for a
# personal key without a SAM.gov role), so every user brings their own key.
# The provider reads no server environment variable: a shared platform key
# would spend one daily allowance across every user.
sam_gov = (
    ProviderBuilder("sam_gov")
    .with_description(
        "Find federal contract notices and check public SAM.gov registrations"
    )
    .with_supported_auth_types("api_key")
    .build()
)

TEST_CREDENTIALS = sam_gov.get_test_credentials()
TEST_INPUT = {
    "credentials": TEST_CREDENTIALS.model_dump(include={"id", "type", "provider"})
}
T = TypeVar("T", bound=BaseModel)


class SamGovInput(BlockSchemaInput):
    credentials: CredentialsMetaInput = sam_gov.credentials_field(
        title="SAM.gov public API key",
        description=(
            "The Public API Key from your SAM.gov Account Details page. A key "
            "without a SAM.gov role allows 10 requests a day; one with a role "
            "allows 1,000."
        ),
    )


class SamGovBlockBase(Block):
    @staticmethod
    async def request(
        credentials: APIKeyCredentials,
        path: str,
        filters: dict[str, str | int],
        *,
        empty_on_404: bool = False,
    ) -> dict | None:
        """GET one SAM.gov API path.

        ``empty_on_404`` returns ``None`` for a 404 with a JSON body, for an API
        that documents 404 as "no data found". SAM.gov's gateway also answers
        404 with no body when the API is unavailable, which stays an error.
        """
        if credentials.provider != "sam_gov":
            raise ValueError("Select a SAM.gov connection.")
        # Both public GET APIs take the key in the query. Each call spends the
        # key's daily allowance, so a throttled call is not repeated, a
        # redirect is not followed, and neither the request URL nor the
        # response body reaches an error message.
        try:
            response = await Requests(raise_for_status=False, retry_max_attempts=1).get(
                f"{API_URL}/{path}",
                params={**filters, "api_key": credentials.api_key.get_secret_value()},
                headers={"Accept": "application/json"},
                allow_redirects=False,
                timeout=30,
            )
        except ResponseTooLargeError:
            raise ValueError(
                "SAM.gov sent more data than a block can read. Use a smaller page size."
            ) from None
        except (ClientError, OSError, ValueError):
            raise ValueError("Could not reach SAM.gov. Try again later.") from None
        if (
            response.status == 404
            and empty_on_404
            and _json_object(response) is not None
        ):
            return None
        if response.status in (401, 403):
            raise ValueError(
                "SAM.gov rejected the API key. Check the Public API Key on your "
                "SAM.gov Account Details page; keys must be renewed every 90 days."
            )
        if response.status == 429:
            raise ValueError(
                "This SAM.gov API key has used its daily request limit. Try again tomorrow."
            )
        if response.status == 400:
            raise ValueError("SAM.gov did not accept the search. Check the filters.")
        if response.status != 200:
            raise ValueError(
                f"SAM.gov returned HTTP {response.status}. Try again later."
            )
        data = _json_object(response)
        if data is None:
            raise ValueError("SAM.gov returned unreadable data.")
        return data


def _json_object(response: Response) -> dict | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def parse(model: type[T], data: object) -> T:
    try:
        return model.model_validate(data)
    except ValidationError:
        raise ValueError("SAM.gov returned incomplete or invalid data.") from None
