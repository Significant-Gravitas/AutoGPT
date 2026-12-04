from backend.data.execution import ExecutionContext
from backend.sdk import (
    APIKeyCredentials,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    MediaFileType,
    SchemaField,
)

from ._base import MrScraperBlockBase
from ._config import mrscraper, mrscraper_credentials_field
from ._fields import (
    block_resources_field,
    browser_rendering_field,
    cookies_field,
    geo_code_field,
    max_age_field,
    max_retries_field,
    timeout_field,
    token_cap_field,
    url_field,
    wait_for_selector_field,
    warm_start_field,
)
from ._requests import MrScraperRequest, scrape_html_request
from ._testdata import TEST_HTML, TEST_PNG, stored_screenshot


class MrScraperScrapeHTMLBlock(MrScraperBlockBase):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = mrscraper_credentials_field()
        url: str = url_field()
        browser_rendering: bool | None = browser_rendering_field()
        timeout: int = timeout_field()
        warm_start: bool = warm_start_field()
        block_resources: bool = block_resources_field()
        wait_for_selector: str | None = wait_for_selector_field()
        geo_code: str | None = geo_code_field()
        max_age: int = max_age_field()
        max_retries: int | None = max_retries_field()
        screenshot: bool = SchemaField(
            description="Capture a screenshot too (forces browser rendering). Set "
            "to true to include a screenshot, or false (default) for none.",
            default=False,
        )
        token_cap: int | None = token_cap_field()
        cookies: str | None = cookies_field()

    class Output(BlockSchemaOutput):
        html: str = SchemaField(description="Raw HTML of the page.")
        screenshot: MediaFileType = SchemaField(
            description="PNG screenshot of the page, when screenshot is true."
        )

    def __init__(self):
        super().__init__(
            id="f8a4ed62-bffe-4cc0-b0f1-24d93508c6a8",
            description="Retrieve the raw HTML of a page. Browser rendering is "
            "optional.",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            # saveResult=true, which the standard always sends, stores a new
            # result in the user's MrScraper dashboard Result tab.
            effect=BlockEffect.EXTERNAL_JUDGED,
            test_input=[
                {
                    "credentials": mrscraper.get_test_credentials().model_dump(),
                    "url": "https://example.com",
                },
                {
                    "credentials": mrscraper.get_test_credentials().model_dump(),
                    "url": "https://example.com",
                    "screenshot": True,
                },
            ],
            test_credentials=mrscraper.get_test_credentials(),
            test_output=[
                ("html", TEST_HTML),
                ("html", TEST_HTML),
                ("screenshot", lambda s: str(s).startswith("data:image/png;base64,")),
            ],
            test_mock={
                "_store_screenshot": stored_screenshot,
                "_send": lambda credentials, request: _mock_answer(request),
            },
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        request = self._request(
            scrape_html_request,
            url=input_data.url,
            browser_rendering=input_data.browser_rendering,
            timeout=input_data.timeout,
            warm_start=input_data.warm_start,
            block_resources=input_data.block_resources,
            wait_for_selector=input_data.wait_for_selector,
            geo_code=input_data.geo_code,
            max_age=input_data.max_age,
            max_retries=input_data.max_retries,
            screenshot=input_data.screenshot,
            token_cap=input_data.token_cap,
            cookies=input_data.cookies,
        )
        body = await self._send(credentials, request)
        yield "html", self._text(body, "html")
        if not input_data.screenshot:
            return
        screenshot = self._json(body).get("screenshot")
        if not isinstance(screenshot, str) or not screenshot:
            raise self._failure("MrScraper returned no screenshot for this page.")
        yield "screenshot", await self._store_screenshot(screenshot, execution_context)


def _mock_answer(request: MrScraperRequest) -> str | dict[str, str]:
    """HTML text, or JSON with the screenshot when the request asks for one."""
    if dict(request.query)["screenshot"] == "false":
        return TEST_HTML
    return {"html": TEST_HTML, "screenshot": TEST_PNG}
