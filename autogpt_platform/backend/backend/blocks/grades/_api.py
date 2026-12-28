"""Shared provider and HTTP client for the Grades.com Reviews API.

Reference: https://app.grades.com/openapi.json
"""

from typing import Annotated, Any

from aiohttp import ClientError
from pydantic import BaseModel, StringConstraints

from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockSchemaInput,
    CredentialsMetaInput,
    ProviderBuilder,
    Requests,
    SchemaField,
)
from backend.util.request import Response, ResponseTooLargeError

API_URL = "https://app.grades.com/api/v1"

# A Grades.com API key reaches the reviews of one account's businesses, so
# every user brings their own key. The provider reads no server environment
# variable: a shared platform key would let every user read one account.
grades = (
    ProviderBuilder("grades")
    .with_description(
        "Read business reviews from Google and other review sites, "
        "draft replies and send review requests"
    )
    .with_supported_auth_types("api_key")
    .build()
)

TEST_CREDENTIALS = grades.get_test_credentials()
TEST_INPUT = {
    "credentials": TEST_CREDENTIALS.model_dump(include={"id", "type", "provider"})
}
# IDs go into the URL path, so only a UUID is accepted.
GradesId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
    ),
]
TEST_BUSINESS_ID = "4b2551e3-0000-4000-8000-000000000001"
TEST_REVIEW_ID = "4b2551e3-0000-4000-8000-000000000002"


class GradesInput(BlockSchemaInput):
    credentials: CredentialsMetaInput = grades.credentials_field(
        title="Grades.com API key",
        description=(
            "A Grades.com API key. Create one in your Grades.com dashboard at "
            "https://my.grades.com/connect."
        ),
    )


class GradesBusinessInput(GradesInput):
    business_id: GradesId = SchemaField(
        description=(
            "ID of the business (location), from the Grades.com List "
            "Businesses block"
        ),
    )


class GradesBlockBase(Block):
    @staticmethod
    async def request(
        credentials: APIKeyCredentials,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict:
        """Send one request to the Grades.com Reviews API and return its JSON body.

        A request is sent once: a review request emails a real customer, so a
        throttled or failed call is never repeated on its own, and a redirect
        is not followed. Neither the key nor the response body reaches an
        error message, except the API's own short ``detail`` sentence.
        """
        if credentials.provider != "grades":
            raise ValueError("Select a Grades.com connection.")
        try:
            response = await Requests(
                raise_for_status=False, retry_max_attempts=1
            ).request(
                method,
                API_URL + path,
                params=params,
                json=body,
                headers={
                    "Authorization": f"Bearer {credentials.api_key.get_secret_value()}",
                    "Accept": "application/json",
                },
                allow_redirects=False,
                timeout=60,
            )
        except ResponseTooLargeError:
            raise ValueError(
                "Grades.com sent more data than a block can read. Ask for fewer results."
            ) from None
        except (ClientError, OSError, ValueError):
            if method != "GET":
                # The connection can break after Grades.com took the request.
                raise ValueError(
                    "The connection to Grades.com broke before it answered, so it is "
                    "not known whether this went through. Check Grades.com before "
                    "running it again; a review request with the same reference is "
                    "never sent twice."
                ) from None
            raise ValueError("Could not reach Grades.com. Try again later.") from None

        data = _json_object(response)
        if 200 <= response.status < 300:
            if data is None:
                raise ValueError("Grades.com returned unreadable data.")
            return data
        if response.status == 401:
            raise ValueError(
                "Grades.com rejected the API key. Create a new key at "
                "https://my.grades.com/connect."
            )
        detail = _detail(data, credentials.api_key.get_secret_value())
        if response.status == 429:
            wait = str(response.headers.get("Retry-After", ""))
            message = "Grades.com received too many requests."
            if wait.isdigit():
                message += f" Try again in {wait} seconds."
            raise ValueError(message)
        if response.status in (400, 402, 403, 404, 409, 422):
            raise ValueError(
                f"Grades.com did not accept the request (HTTP {response.status})"
                + (f": {detail}" if detail else ".")
            )
        raise ValueError(
            f"Grades.com returned HTTP {response.status}. Try again later."
        )


def _json_object(response: Response) -> dict | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _detail(data: dict | None, key: str = "") -> str:
    """The API's short problem sentence (``detail`` or ``title``), without the key."""
    if not data:
        return ""
    text = data.get("detail") or data.get("title") or ""
    if not isinstance(text, str):
        return ""
    if key:
        text = text.replace(key, "[hidden]")
    return text[:300]


class GradesBusiness(BaseModel):
    id: str
    name: str
    location: str | None = None
    city: str | None = None
    website: str | None = None


class GradesReview(BaseModel):
    id: str
    site: str | None = None
    rating: float | None = None
    recommendation: bool | None = None
    author: str | None = None
    text: str | None = None
    note: str | None = None
    published_at: str | None = None
    url: str | None = None
    reply: str | None = None
    needs_reply: bool | None = None
