import re
from typing import Any, Literal
from urllib.parse import unquote

from pydantic import BaseModel

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.hubspot._auth import (
    COMPANY_SCOPES,
    CONTACT_SCOPES,
    DEAL_READ_SCOPES,
    DEAL_SCOPES,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HubSpotCredentials,
    HubSpotCredentialsField,
    HubSpotCredentialsInput,
)
from backend.data.model import SchemaField
from backend.util.request import HTTPClientError, Requests

API_URL = "https://api.hubapi.com"
DEALS_URL = f"{API_URL}/crm/v3/objects/deals"
# HubSpot's limit for one filter group, the only one Search Deals sends.
MAX_SEARCH_FILTERS = 6
# What HubSpot's search returns for a deal by default, plus the owner.
DEFAULT_DEAL_PROPERTIES = [
    "dealname",
    "amount",
    "dealstage",
    "pipeline",
    "closedate",
    "hubspot_owner_id",
    "createdate",
    "hs_lastmodifieddate",
]


class HubSpotDealStage(BaseModel):
    pipeline_id: str
    pipeline_label: str
    stage_id: str
    stage_label: str
    display_order: int
    probability: float | None
    is_closed: bool | None


class _HubSpotDealsAPI:
    """One mockable entry point for a deal block's HubSpot requests: ``test_mock``
    replaces ``call_hubspot``, so every request a block makes goes through it."""

    @staticmethod
    async def call_hubspot(
        credentials: HubSpotCredentials,
        method: str,
        url: str,
        *,
        read_only: bool = False,
        missing_deal: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        # A read is retried on a 429 or 5xx; a write never is, so a retried
        # create can't make a second deal.
        requests = Requests(retry_max_attempts=3) if read_only else Requests()
        try:
            response = await requests.request(
                method, url, headers=_headers(credentials), **kwargs
            )
        except HTTPClientError as e:
            # HubSpot answers for a deal it doesn't have with an HTML 404 page.
            if missing_deal and e.status_code == 404:
                raise ValueError(
                    f"HubSpot has no deal {missing_deal} (it may have been deleted)"
                ) from e
            raise
        return response.json()


class HubSpotDealBlock(_HubSpotDealsAPI, Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(DEAL_SCOPES)
        operation: Literal["create", "update"] = SchemaField(
            description="Operation to perform (create, update)",
            default="create",
            advanced=False,
        )
        deal_data: dict = SchemaField(
            description="Deal properties by internal name, e.g. dealname, amount, "
            "dealstage, pipeline, closedate. Stages and pipelines are set by ID.",
            default_factory=dict,
            advanced=False,
        )
        deal_id: str = SchemaField(
            description="ID of the deal to update", default="", advanced=False
        )

    class Output(BlockSchemaOutput):
        deal: dict = SchemaField(description="The deal as HubSpot returns it")
        status: str = SchemaField(description="Operation status")

    def __init__(self):
        super().__init__(
            id="170582a4-278b-48ba-8a16-3857a081dabb",
            description="Creates or updates a HubSpot deal",
            categories={BlockCategory.CRM},
            input_schema=HubSpotDealBlock.Input,
            output_schema=HubSpotDealBlock.Output,
            effect=BlockEffect.EXTERNAL_JUDGED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "deal_data": {"dealname": "Acme renewal", "amount": "5000"},
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("deal", {"id": "123"}), ("status", "created")],
            test_mock={"call_hubspot": lambda *args, **kwargs: {"id": "123"}},
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        body = {"properties": input_data.deal_data}
        if input_data.operation == "create":
            if input_data.deal_id.strip():
                raise ValueError(
                    "deal_id is set, so set operation to update to change that deal, "
                    "or clear deal_id to create a new one"
                )
            yield "deal", await self.call_hubspot(
                credentials, "POST", DEALS_URL, json=body
            )
            yield "status", "created"
            return

        if not input_data.deal_id:
            raise ValueError("Set deal_id to the ID of the deal to update")
        deal_id = _record_id(input_data.deal_id, "deal_id")
        yield "deal", await self.call_hubspot(
            credentials, "PATCH", _deal_url(deal_id), missing_deal=deal_id, json=body
        )
        yield "status", "updated"


class HubSpotGetDealBlock(_HubSpotDealsAPI, Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(DEAL_READ_SCOPES)
        deal_id: str = SchemaField(description="ID of the deal")
        properties: list[str] = SchemaField(
            description="Deal properties to return. HubSpot leaves out a name it "
            "does not know.",
            default_factory=lambda: list(DEFAULT_DEAL_PROPERTIES),
        )

    class Output(BlockSchemaOutput):
        deal: dict = SchemaField(
            description="The deal as HubSpot returns it. Its associations hold only "
            "HubSpot's first page; contact_ids and company_ids list them all."
        )
        contact_ids: list[str] = SchemaField(
            description="IDs of all the contacts on the deal"
        )
        company_ids: list[str] = SchemaField(
            description="IDs of all the companies on the deal"
        )
        status: str = SchemaField(description="Operation status")

    def __init__(self):
        super().__init__(
            id="a02c16e1-2710-4c61-b8a3-30cad8839b75",
            description="Gets a HubSpot deal by ID, with its contacts and companies",
            categories={BlockCategory.CRM},
            input_schema=HubSpotGetDealBlock.Input,
            output_schema=HubSpotGetDealBlock.Output,
            effect=BlockEffect.READ,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "deal_id": "123"},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("deal", {"id": "123", "properties": {"dealname": "Acme renewal"}}),
                ("contact_ids", []),
                ("company_ids", []),
                ("status", "retrieved"),
            ],
            test_mock={
                "call_hubspot": lambda *args, **kwargs: {
                    "id": "123",
                    "properties": {"dealname": "Acme renewal"},
                }
            },
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        deal_id = _record_id(input_data.deal_id, "deal_id")
        deal = await self.call_hubspot(
            credentials,
            "GET",
            _deal_url(deal_id),
            read_only=True,
            missing_deal=deal_id,
            params={
                "properties": ",".join(input_data.properties),
                "associations": "contacts,companies",
            },
        )
        associations = deal.get("associations") or {}
        yield "deal", deal
        yield "contact_ids", await self._associated_ids(
            credentials, deal_id, associations, "contacts"
        )
        yield "company_ids", await self._associated_ids(
            credentials, deal_id, associations, "companies"
        )
        yield "status", "retrieved"

    async def _associated_ids(
        self,
        credentials: HubSpotCredentials,
        deal_id: str,
        associations: dict[str, Any],
        object_type: str,
    ) -> list[str]:
        # HubSpot inlines 100 and pages the rest, and lists a record once per
        # association type, so an ID can repeat.
        page = associations.get(object_type) or {}
        results = list(page.get("results", []))
        while after := ((page.get("paging") or {}).get("next") or {}).get("after"):
            page = await self.call_hubspot(
                credentials,
                "GET",
                f"{_deal_url(deal_id)}/associations/{object_type}",
                read_only=True,
                # A cursor can come back percent-encoded; decoded once, it's sent
                # as HubSpot issued it, and a plain one is unchanged.
                params={"after": unquote(after)},
            )
            results += page.get("results", [])
        return list(dict.fromkeys(str(r["id"]) for r in results))


class HubSpotSearchDealsBlock(_HubSpotDealsAPI, Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(DEAL_READ_SCOPES)
        query: str = SchemaField(
            description="Text to find in the deal name, pipeline, stage, "
            "description or type",
            default="",
            advanced=False,
        )
        pipeline_id: str = SchemaField(
            description="Only deals in this pipeline", default="", advanced=False
        )
        stage_id: str = SchemaField(
            description="Only deals in this stage", default="", advanced=False
        )
        filters: list[dict] = SchemaField(
            description="More HubSpot filters, all of which must match, e.g. "
            '{"propertyName": "amount", "operator": "GT", "value": "1000"}. '
            "HubSpot allows 6 per search, counting pipeline_id and stage_id.",
            default_factory=list,
        )
        sort_by: str = SchemaField(
            description="Deal property to sort by, e.g. closedate", default=""
        )
        sort_direction: Literal["ASCENDING", "DESCENDING"] = SchemaField(
            description="Sort order when sort_by is set", default="DESCENDING"
        )
        properties: list[str] = SchemaField(
            description="Deal properties to return",
            default_factory=lambda: list(DEFAULT_DEAL_PROPERTIES),
        )
        limit: int = SchemaField(
            description="Deals per page, at most 200", default=100, ge=1, le=200
        )
        after: str = SchemaField(
            description="next_after from the previous page, to get the next one",
            default="",
        )

    class Output(BlockSchemaOutput):
        deals: list[dict] = SchemaField(
            description="Matching deals, as HubSpot returns them"
        )
        total: int = SchemaField(description="How many deals match in all")
        next_after: str = SchemaField(
            description="Cursor for the next page; empty on the last page"
        )
        status: str = SchemaField(description="Operation status")

    def __init__(self):
        super().__init__(
            id="34fc71d1-3f07-4d15-a35a-67663849e4eb",
            description="Searches HubSpot deals by text, pipeline, stage or any "
            "deal property; HubSpot's search trails writes by a few seconds, so a "
            "deal created or changed just before may not be found yet",
            categories={BlockCategory.CRM},
            input_schema=HubSpotSearchDealsBlock.Input,
            output_schema=HubSpotSearchDealsBlock.Output,
            effect=BlockEffect.READ,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "query": "acme"},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("deals", [{"id": "1"}]),
                ("total", 3),
                ("next_after", "1"),
                ("status", "retrieved"),
            ],
            test_mock={
                "call_hubspot": lambda *args, **kwargs: {
                    "total": 3,
                    "results": [{"id": "1"}],
                    "paging": {"next": {"after": "1"}},
                }
            },
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        result = await self.call_hubspot(
            credentials,
            "POST",
            f"{DEALS_URL}/search",
            read_only=True,
            json=_search_body(input_data),
        )
        yield "deals", result.get("results", [])
        yield "total", result.get("total", 0)
        yield "next_after", ((result.get("paging") or {}).get("next") or {}).get(
            "after", ""
        )
        yield "status", "retrieved"


class HubSpotAssociateDealBlock(_HubSpotDealsAPI, Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(
            DEAL_SCOPES | CONTACT_SCOPES | COMPANY_SCOPES
        )
        deal_id: str = SchemaField(description="ID of the deal")
        object_type: Literal["contact", "company"] = SchemaField(
            description="What to associate the deal with",
            default="contact",
            advanced=False,
        )
        object_id: str = SchemaField(description="ID of the contact or company")

    class Output(BlockSchemaOutput):
        association: dict = SchemaField(
            description="HubSpot's report of the association it made"
        )
        status: str = SchemaField(description="Operation status")

    def __init__(self):
        super().__init__(
            id="175eac91-7687-46ed-bb06-f2c34358f8c1",
            description="Associates a HubSpot deal with a contact or a company",
            categories={BlockCategory.CRM},
            input_schema=HubSpotAssociateDealBlock.Input,
            output_schema=HubSpotAssociateDealBlock.Output,
            effect=BlockEffect.EXTERNAL_JUDGED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "deal_id": "9",
                "object_id": "42",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("association", {"status": "COMPLETE", "numErrors": 0}),
                ("status", "associated"),
            ],
            test_mock={
                "call_hubspot": lambda *args, **kwargs: {
                    "status": "COMPLETE",
                    "numErrors": 0,
                }
            },
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        deal_id = _record_id(input_data.deal_id, "deal_id")
        object_id = _record_id(input_data.object_id, "object_id")
        result = await self.call_hubspot(
            credentials,
            "PUT",
            f"{API_URL}/crm/v4/objects/deal/{deal_id}/associations/default/"
            f"{input_data.object_type}/{object_id}",
        )
        # HubSpot answers with a batch whose status says whether it finished.
        if result.get("numErrors") or result.get("status") != "COMPLETE":
            raise ValueError(
                f"HubSpot did not associate the deal ({result.get('status')}): "
                f"{result.get('errors') or 'no errors given'}"
            )
        yield "association", result
        yield "status", "associated"


class HubSpotDealPipelinesBlock(_HubSpotDealsAPI, Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(DEAL_READ_SCOPES)

    class Output(BlockSchemaOutput):
        pipelines: list[dict] = SchemaField(
            description="Each deal pipeline with its stages, as HubSpot returns them"
        )
        stages: list[HubSpotDealStage] = SchemaField(
            description="Every stage of every pipeline, one row each; probability "
            "runs from 0 to 1"
        )
        status: str = SchemaField(description="Operation status")

    def __init__(self):
        super().__init__(
            id="27f4ea39-6a2c-4795-8ee8-5ec9daf8d03c",
            description="Lists the HubSpot deal pipelines and their stages",
            categories={BlockCategory.CRM},
            input_schema=HubSpotDealPipelinesBlock.Input,
            output_schema=HubSpotDealPipelinesBlock.Output,
            effect=BlockEffect.READ,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("pipelines", list),
                (
                    "stages",
                    [
                        HubSpotDealStage(
                            pipeline_id="default",
                            pipeline_label="Sales",
                            stage_id="won",
                            stage_label="Closed won",
                            display_order=0,
                            probability=1.0,
                            is_closed=True,
                        )
                    ],
                ),
                ("status", "retrieved"),
            ],
            test_mock={"call_hubspot": lambda *args, **kwargs: _TEST_PIPELINES},
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        response = await self.call_hubspot(
            credentials, "GET", f"{API_URL}/crm/v3/pipelines/deals", read_only=True
        )
        pipelines = response.get("results", [])
        yield "pipelines", pipelines
        yield "stages", [
            _stage(pipeline, stage)
            for pipeline in pipelines
            for stage in pipeline.get("stages", [])
        ]
        yield "status", "retrieved"


_TEST_PIPELINES = {
    "results": [
        {
            "id": "default",
            "label": "Sales",
            "stages": [
                {
                    "id": "won",
                    "label": "Closed won",
                    "displayOrder": 0,
                    "metadata": {"probability": "1.0", "isClosed": "true"},
                }
            ],
        }
    ]
}


def _headers(credentials: HubSpotCredentials) -> dict[str, str]:
    return {
        "Authorization": credentials.auth_header(),
        "Content-Type": "application/json",
    }


def _deal_url(deal_id: str) -> str:
    return f"{DEALS_URL}/{_record_id(deal_id, 'deal_id')}"


def _record_id(value: str, field: str) -> str:
    # Digits only, so an ID can never move a request off its record's own path.
    value = value.strip()
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{field} must be a HubSpot record ID, a number such as 1234")
    return value


def _search_body(input_data: HubSpotSearchDealsBlock.Input) -> dict[str, Any]:
    filters = list(input_data.filters)
    if input_data.pipeline_id:
        filters.append(
            {
                "propertyName": "pipeline",
                "operator": "EQ",
                "value": input_data.pipeline_id,
            }
        )
    if input_data.stage_id:
        filters.append(
            {
                "propertyName": "dealstage",
                "operator": "EQ",
                "value": input_data.stage_id,
            }
        )
    if len(filters) > MAX_SEARCH_FILTERS:
        raise ValueError(
            f"HubSpot allows at most {MAX_SEARCH_FILTERS} filters in a search, "
            f"counting pipeline_id and stage_id; this one has {len(filters)}"
        )
    body: dict[str, Any] = {
        "filterGroups": [{"filters": filters}] if filters else [],
        "properties": input_data.properties,
        "limit": input_data.limit,
    }
    if input_data.query:
        body["query"] = input_data.query
    if input_data.sort_by:
        body["sorts"] = [
            {"propertyName": input_data.sort_by, "direction": input_data.sort_direction}
        ]
    if input_data.after:
        body["after"] = input_data.after
    return body


def _stage(pipeline: dict[str, Any], stage: dict[str, Any]) -> HubSpotDealStage:
    # The model parses HubSpot's string metadata ("0.2", "true").
    metadata = stage.get("metadata") or {}
    return HubSpotDealStage(
        pipeline_id=str(pipeline["id"]),
        pipeline_label=pipeline.get("label", ""),
        stage_id=str(stage["id"]),
        stage_label=stage.get("label", ""),
        display_order=stage.get("displayOrder", 0),
        probability=metadata.get("probability"),
        is_closed=metadata.get("isClosed"),
    )
