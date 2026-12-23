"""Read-only client for Gusto's App Integrations API.

Reference: https://docs.gusto.com/app-integrations/reference
A Gusto app's first keys reach only the demo host; production keys arrive after
Gusto approves the app. GUSTO_USE_DEMO picks the host the keys belong to, and
every connection remembers the host it was made on so its tokens are never sent
to the other one.
"""

import os
from typing import Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError

from backend.sdk import OAuth2Credentials, Requests, SecretStr
from backend.util.request import HTTPClientError, HTTPServerError, Response

Environment = Literal["demo", "production"]
HOSTS: dict[Environment, str] = {
    "demo": "https://api.gusto-demo.com",
    "production": "https://api.gusto.com",
}
# Gusto serves each dated version for at least twelve months after release.
API_VERSION = "2026-12-01"
COMPANY_SCOPE = "companies:read"
PAYROLL_SCOPE = "payrolls:read"
Model = TypeVar("Model", bound=BaseModel)


class Company(BaseModel):
    uuid: UUID
    name: str = Field(min_length=1)


def configured_environment() -> Environment:
    flag = os.getenv("GUSTO_USE_DEMO", "").strip().lower()
    return "demo" if flag in {"1", "true", "yes", "on"} else "production"


def environment(credentials: OAuth2Credentials | None = None) -> Environment:
    """The configured host, after checking that *credentials* were made on it."""
    name = configured_environment()
    if credentials and (
        credentials.provider != "gusto"
        or credentials.metadata.get("environment") != name
    ):
        raise ValueError(
            f"This Gusto connection was made on a different Gusto environment "
            f"than the {name} one this server uses. Reconnect Gusto."
        )
    return name


def connected_company(credentials: OAuth2Credentials, scope: str) -> UUID:
    if scope not in credentials.scopes:
        raise ValueError(f"Reconnect Gusto with {scope} permission.")
    try:
        return UUID(str(credentials.metadata.get("company_id")))
    except ValueError:
        raise ValueError("Reconnect Gusto and select a company.") from None


async def get_company(
    env: Environment, access_token: SecretStr, company_id: UUID
) -> Company:
    response = await get(env, access_token, f"companies/{company_id}")
    company = decode(response, Company)
    if company.uuid != company_id:
        raise ValueError("Gusto returned a different company. Reconnect Gusto.")
    return company


async def get(
    env: Environment,
    access_token: SecretStr,
    path: str,
    params: dict[str, str | int] | None = None,
) -> Response:
    response = await Requests(raise_for_status=False).get(
        f"{HOSTS[env]}/v1/{path}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {access_token.get_secret_value()}",
            "X-Gusto-API-Version": API_VERSION,
        },
        params=params,
        allow_redirects=False,
    )
    if response.ok:
        return response
    if response.status in (401, 403):
        message = (
            "Gusto denied access. Reconnect Gusto as a primary or full access "
            "administrator of the company."
        )
        raise ValueError(message) from HTTPClientError(message, response.status)
    if response.status == 429:
        raise ValueError(
            "Gusto allows 200 requests a minute per connection. Try again shortly."
        )
    if response.status in (400, 422) and params:
        raise ValueError(
            f"Gusto rejected the payroll request (HTTP {response.status}). "
            "Check the dates and filters."
        )
    message = f"Gusto request failed (HTTP {response.status})."
    if response.status >= 500:
        raise HTTPServerError(message, response.status)
    raise ValueError(message)


def decode(response: Response, model: type[Model]) -> Model:
    try:
        return model.model_validate_json(response.content, strict=True)
    except ValidationError:
        # Validation errors include the raw input, which can contain payroll data.
        raise ValueError("Gusto returned an invalid response.") from None
