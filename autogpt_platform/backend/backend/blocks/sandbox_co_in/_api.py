"""Client for Sandbox.co.in's REST API.

Reference: https://developer.sandbox.co.in/
The key and secret buy an access token that lasts 24 hours (POST /authenticate).
Each call sends the token, with no "Bearer" in front, beside the key. Nothing
is retried: a live call spends the account's credits, so a lost reply is not
sent again.
"""

import re
from typing import Any

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, ValidationError

from backend.sdk import Requests, UserPasswordCredentials
from backend.util.request import (
    HTTPServerError,
    Response,
    ResponseTooLargeError,
    UnresolvableHostError,
)

from ._errors import (
    TRY_LATER,
    SandboxUnavailableError,
    call_refusal,
    signing_in_refusal,
)
from ._keys import SandboxKeys, sandbox_keys

API_VERSION = "1.0"
TIMEOUT = ClientTimeout(total=60)
_UNANSWERED = (
    ClientError,
    TimeoutError,
    OSError,
    ResponseTooLargeError,
    UnresolvableHostError,
)
_HEADER_SAFE = re.compile(r"[\x21-\x7e]+")
Params = dict[str, str]


class SandboxAPI:
    """One block run's client. It signs in on its first call and keeps the token
    only as long as the run."""

    def __init__(self, credentials: UserPasswordCredentials):
        self.keys: SandboxKeys = sandbox_keys(credentials)
        self._token = ""

    async def post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        params: Params | None = None,
        cached: bool = False,
    ) -> Any:
        """Sandbox's `data` for the call. `cached` accepts an answer Sandbox kept
        from an earlier call, where the API offers one."""
        token = await self._access_token()
        headers = {**self._headers(), "authorization": token}
        if cached:
            headers["x-accept-cache"] = "true"
        response = await self._send(
            "POST", path, headers=headers, json=body, params=params
        )
        if response is None:
            raise SandboxUnavailableError(f"Sandbox did not answer. {TRY_LATER}")
        if not response.ok:
            raise call_refusal(
                response.status, response.content, self._secrets, self.keys.environment
            )
        return _data(response)

    async def _access_token(self) -> str:
        if self._token:
            return self._token
        headers = {**self._headers(), "x-api-secret": self.keys.secret}
        response = await self._send("POST", "/authenticate", headers=headers)
        if response is None:
            raise SandboxUnavailableError(
                f"Sandbox did not answer when asked to sign in. {TRY_LATER}"
            )
        if not response.ok:
            raise signing_in_refusal(response.status, response.content, self._secrets)
        self._token = _token(response)
        return self._token

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.keys.key,
            "x-api-version": API_VERSION,
            "accept": "application/json",
        }

    @property
    def _secrets(self) -> tuple[str, ...]:
        return (self.keys.key, self.keys.secret, self._token)

    async def _send(self, method: str, path: str, **request: Any) -> Response | None:
        try:
            return await Requests(raise_for_status=False, retry_max_attempts=1).request(
                method,
                f"{self.keys.host}{path}",
                timeout=TIMEOUT,
                # The request carries the key and a secret or token; a redirect
                # would send them on.
                allow_redirects=False,
                **request,
            )
        except _UNANSWERED:
            return None


class _Reply(BaseModel):
    data: Any = None


class _TokenData(BaseModel):
    access_token: str


class _TokenReply(BaseModel):
    data: _TokenData


def _data(response: Response) -> Any:
    try:
        return _Reply.model_validate_json(response.content).data
    except ValidationError:
        raise HTTPServerError(
            f"Sandbox sent a reply that could not be read. {TRY_LATER}", 502
        ) from None


def _token(response: Response) -> str:
    try:
        token = _TokenReply.model_validate_json(response.content).data.access_token
    except ValidationError:
        token = ""
    token = token.strip()
    if not _HEADER_SAFE.fullmatch(token):
        raise HTTPServerError(
            "Sandbox accepted the API key and secret but sent no access token it "
            f"could use. {TRY_LATER}",
            502,
        )
    return token
