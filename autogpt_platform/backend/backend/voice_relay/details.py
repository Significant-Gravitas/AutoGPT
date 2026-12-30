"""The relay's reader of what the person has said, for the call's screen.

Every call reads it after each of the person's turns, from the captions so
far, for the profile that fills in while they talk (live); the post-call job
reads it once more from the transcript of record for the profile the call
ends on. Both go through ``onboarding_interview_details``, so the prompt and
schema are the REST API's too. Each read is given the profile's rows as they
stand, which it keeps unless the person has since said otherwise.
"""

from typing import Protocol, runtime_checkable

from google.genai import Client

from backend.copilot.onboarding_interview_details import (
    DetailsRead,
    ProfileRows,
    extract_details,
)
from backend.voice_relay.config import DETAILS_MODEL


@runtime_checkable
class DetailsReader(Protocol):
    async def __call__(
        self, lines: list[tuple[str, str]], rows: ProfileRows | None = None
    ) -> DetailsRead: ...


class GeminiDetailsReader:
    def __init__(self, client: Client, *, model: str = DETAILS_MODEL) -> None:
        self._client = client
        self._model = model

    async def __call__(
        self, lines: list[tuple[str, str]], rows: ProfileRows | None = None
    ) -> DetailsRead:
        return await extract_details(
            self._client, model=self._model, lines=lines, rows=rows
        )
