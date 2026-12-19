from enum import Enum
from typing import Any, Optional

from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from . import _api
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, tinyfish
from ._test import AGENT_RESPONSE


class BrowserProfile(str, Enum):
    LITE = "lite"
    STEALTH = "stealth"


class TinyFishWebAgentBlock(Block):
    # A run can take up to the 600-second Agent request; leave a minute for cleanup.
    direct_run_timeout_seconds = _api.AGENT_TIMEOUT_SECONDS + 60

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = tinyfish.credentials_field(
            description="The TinyFish integration can be used with an API key."
        )
        url: str = SchemaField(description="The page the agent starts on")
        goal: str = SchemaField(
            description="What the agent should do, in plain language. Say what "
            "to return and in what shape, e.g. 'Return a JSON array of the "
            "first 5 products with name and price'",
            min_length=1,
        )
        browser_profile: BrowserProfile = SchemaField(
            description="Use stealth for sites with bot protection",
            default=BrowserProfile.LITE,
            advanced=True,
        )
        proxy_country: Optional[str] = SchemaField(
            description="Two-letter country code to route the browser through a "
            "proxy in that country, e.g. US",
            default=None,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        result: Any = SchemaField(description="What the agent returned")
        status: str = SchemaField(description="The final run status")
        run_id: str = SchemaField(description="The TinyFish run ID")
        num_of_steps: int = SchemaField(description="How many steps the agent took")

    def __init__(self):
        super().__init__(
            id="b71e4c09-3a8d-4f25-9e6b-0c5f2a8d4e71",
            description="Give a TinyFish web agent a starting URL and a goal; it "
            "works through the site in a cloud browser and returns the result",
            categories={BlockCategory.AGENT, BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "url": "https://scrapeme.live/shop",
                "goal": "Return the first product's name and price as JSON",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("result", AGENT_RESPONSE["result"]),
                ("status", "COMPLETED"),
                ("run_id", AGENT_RESPONSE["run_id"]),
                ("num_of_steps", 4),
            ],
            test_mock={"call_agent": lambda *args, **kwargs: AGENT_RESPONSE},
            # A goal can submit forms or change data on another site in the user's name.
            effect=BlockEffect.EXTERNAL,
        )

    @staticmethod
    async def call_agent(
        credentials: APIKeyCredentials, body: dict[str, Any]
    ) -> dict[str, Any]:
        return await _api.run_agent(credentials, body)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        body: dict[str, Any] = {
            "url": input_data.url.strip(),
            "goal": input_data.goal,
            "browser_profile": input_data.browser_profile.value,
        }
        if input_data.proxy_country and input_data.proxy_country.strip():
            body["proxy_config"] = {
                "enabled": True,
                "country_code": input_data.proxy_country.strip().upper(),
            }

        response = await self.call_agent(credentials, body)
        status = str(response.get("status") or "")
        if status.upper() != "COMPLETED":
            error = response.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            raise ValueError(
                f"TinyFish run {response.get('run_id')} ended with status "
                f"{status or 'unknown'}: {message or 'no error message'}"
            )
        yield "result", response.get("result")
        yield "status", status
        yield "run_id", response.get("run_id") or ""
        yield "num_of_steps", response.get("num_of_steps") or 0
