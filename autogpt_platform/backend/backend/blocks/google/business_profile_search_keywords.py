from datetime import date, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField

from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GoogleCredentials,
    GoogleCredentialsField,
    GoogleCredentialsInput,
)
from ._business_profile_api import (
    BUSINESS_SCOPE,
    GOOGLE_BUSINESS_PROFILE_DISABLED,
    PERFORMANCE_API,
    as_dict,
    call_business_profile,
    json_objects,
    resolve_location,
)
from ._business_profile_models import translate_errors
from .business_profile_locations import LOCATION_INPUT_DESCRIPTION

# Google keeps about six months of search keywords, by month.
_MAX_MONTHS = 6
_PAGE_SIZE = 100
# At most 2,000 keywords a run; Google doesn't say its pages are in order.
_MAX_PAGES = 20


class SearchKeyword(BaseModel):
    """A search people used to find the business on Google."""

    keyword: str = Field(description="The search, lower-cased")
    impressions: int = Field(
        description="Unique people who found the business with it, summed over the months"
    )
    below_threshold: bool = Field(
        default=False,
        description="Too few to count: Google only says it was fewer than impressions",
    )


def to_keyword(raw: dict[str, Any]) -> SearchKeyword:
    value = as_dict(raw.get("insightsValue"))
    exact = value.get("value")
    return SearchKeyword(
        keyword=str(raw.get("searchKeyword") or ""),
        impressions=int(exact if exact is not None else value.get("threshold") or 0),
        below_threshold=exact is None and value.get("threshold") is not None,
    )


_TEST_KEYWORDS = [
    {"searchKeyword": "bakery near me", "insightsValue": {"value": "412"}},
    {"searchKeyword": "sourdough springfield", "insightsValue": {"threshold": "15"}},
]


class GoogleBusinessProfileGetSearchKeywordsBlock(Block):
    """The searches people used to find a location on Google Search and Maps."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        months: int = SchemaField(
            description="How many months to cover, ending with last month",
            default=3,
            ge=1,
            le=_MAX_MONTHS,
        )
        max_keywords: int = SchemaField(
            description="Most keywords to return, the most used first",
            default=50,
            ge=1,
            le=500,
        )

    class Output(BlockSchemaOutput):
        keywords: list[SearchKeyword] = SchemaField(
            description="The searches, the most used first"
        )
        start_month: str = SchemaField(description="The first month covered (YYYY-MM)")
        end_month: str = SchemaField(description="The last month covered (YYYY-MM)")
        complete: bool = SchemaField(
            description=(
                "False when Google had more searches than the block reads; the "
                "list then ranks only those it read"
            )
        )

    def __init__(self):
        super().__init__(
            id="7b088acd-4ec9-4103-a8bf-55d8afe84e6b",
            display_name="Get Google Business Profile Search Keywords",
            description=(
                "Lists the searches people typed on Google Search and Maps before "
                "finding a business, with how many people used each, over the last "
                "few months."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=GoogleBusinessProfileGetSearchKeywordsBlock.Input,
            output_schema=GoogleBusinessProfileGetSearchKeywordsBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": "locations/9876543210",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("keywords", [to_keyword(raw) for raw in _TEST_KEYWORDS]),
                ("start_month", str),
                ("end_month", str),
                ("complete", True),
            ],
            test_mock={"_fetch": lambda *args, **kwargs: (_TEST_KEYWORDS, True)},
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        first, last = keyword_months(input_data.months, _today())
        found, complete = await translate_errors(
            self._fetch(credentials, input_data, first, last), self.name, self.id
        )
        keywords = sorted(
            (to_keyword(raw) for raw in found),
            key=lambda k: (k.below_threshold, -k.impressions, k.keyword),
        )
        yield "keywords", keywords[: input_data.max_keywords]
        yield "start_month", first.strftime("%Y-%m")
        yield "end_month", last.strftime("%Y-%m")
        yield "complete", complete

    @staticmethod
    async def _fetch(
        credentials: GoogleCredentials, query: Input, first: date, last: date
    ) -> tuple[list[dict[str, Any]], bool]:
        """Every keyword Google has for the months, and whether that was all.

        Every page is read before ranking: a later page can hold the most used.
        """
        ref = await resolve_location(credentials, query.location, need_account=False)
        url = f"{PERFORMANCE_API}/{ref.location}/searchkeywords/impressions/monthly"
        params: dict[str, Any] = {
            "monthlyRange.startMonth.year": first.year,
            "monthlyRange.startMonth.month": first.month,
            "monthlyRange.endMonth.year": last.year,
            "monthlyRange.endMonth.month": last.month,
            "pageSize": _PAGE_SIZE,
        }
        found: list[dict[str, Any]] = []
        token = ""
        for _ in range(_MAX_PAGES):
            page_params = {**params, "pageToken": token} if token else params
            reply = await call_business_profile(
                "GET", url, credentials, params=page_params
            )
            found += json_objects(reply.get("searchKeywordsCounts"))
            token = str(reply.get("nextPageToken") or "")
            if not token:
                return found, True
        return found, False


def keyword_months(months: int, today: date) -> tuple[date, date]:
    """The first days of the first and last months to cover: the ``months``
    whole months before this one, which Google hasn't finished counting."""
    last = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
    year, month = divmod(last.year * 12 + last.month - 1 - (months - 1), 12)
    return date(year, month + 1, 1), last


def _today() -> date:
    return datetime.now(timezone.utc).date()
