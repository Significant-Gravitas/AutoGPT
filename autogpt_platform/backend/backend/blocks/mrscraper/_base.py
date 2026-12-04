from collections.abc import Callable
from typing import Any, ParamSpec

from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials, Block, MediaFileType
from backend.util.exceptions import BlockExecutionError, BlockInputError

from ._client import MrScraperError, error_message, send, store_screenshot
from ._inputs import MrScraperInputError
from ._requests import MrScraperRequest

P = ParamSpec("P")


class MrScraperBlockBase(Block):
    """MrScraper's refusals as this block's errors: an input the standard refuses
    is a BlockInputError, and a failed or unusable answer a BlockExecutionError.
    The upstream call and screenshot storage are methods block tests can mock."""

    def _request(
        self,
        build: Callable[P, MrScraperRequest],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> MrScraperRequest:
        try:
            return build(*args, **kwargs)
        except MrScraperInputError as e:
            raise BlockInputError(
                message=str(e), block_name=self.name, block_id=self.id
            ) from e

    async def _send(
        self, credentials: APIKeyCredentials, request: MrScraperRequest
    ) -> Any:
        try:
            return await send(credentials, request)
        except MrScraperError as e:
            raise self._failure(str(e)) from e

    async def _store_screenshot(
        self, screenshot: str, execution_context: ExecutionContext
    ) -> MediaFileType:
        return await store_screenshot(screenshot, execution_context)

    def _json(self, body: Any) -> dict[str, Any]:
        """A JSON object body, as the services that answer in JSON return."""
        if not isinstance(body, dict):
            raise self._failure(
                f"MrScraper returned an unexpected response: {error_message(body)}"
            )
        return body

    def _text(self, body: Any, key: str) -> str:
        """A plain-text body itself, or the named string field of a JSON body."""
        value = body.get(key) if isinstance(body, dict) else body
        if not isinstance(value, str):
            raise self._failure(f"MrScraper returned no {key} for this page.")
        return value

    def _failure(self, message: str) -> BlockExecutionError:
        return BlockExecutionError(
            message=message, block_name=self.name, block_id=self.id
        )
