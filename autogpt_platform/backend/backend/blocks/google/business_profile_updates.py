from typing import Any, Literal

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.exceptions import BlockInputError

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
    INFO_API,
    LOCATION_FIELDS,
    BusinessProfileInputError,
    as_dict,
    call_business_profile,
    json_objects,
    resolve_location,
)
from ._business_profile_hours import (
    OpeningHours,
    SpecialHours,
    merge_regular_hours,
    merge_special_hours,
)
from ._business_profile_models import BusinessLocation, to_location, translate_errors
from .business_profile_locations import (
    LOCATION_INPUT_DESCRIPTION,
    TEST_ACCOUNT,
    TEST_LOCATION,
    TEST_LOCATION_RAW,
)

_TEST_LOCATION_NAME = f"{TEST_ACCOUNT}/{TEST_LOCATION_RAW['name']}"


class GoogleBusinessProfileUpdateHoursBlock(Block):
    """Change a location's regular or holiday hours on Google."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        regular_hours: list[OpeningHours] = SchemaField(
            description=(
                "New hours for the days named, e.g. MONDAY 09:00 to 17:00. Name a day "
                "twice for a break, or mark it closed. Other days keep their hours"
            ),
            default_factory=list,
        )
        special_hours: list[SpecialHours] = SchemaField(
            description="Hours for dates that differ, such as holidays; each replaces that date's",
            default_factory=list,
        )
        remove_special_dates: list[str] = SchemaField(
            description="Dates (YYYY-MM-DD) to put back on the regular hours",
            default_factory=list,
            advanced=True,
        )
        replace_all_regular_hours: bool = SchemaField(
            description="Make regular_hours the whole week: days not named become closed",
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        location: BusinessLocation = SchemaField(
            description="The location as it reads after the change"
        )

    def __init__(self):
        super().__init__(
            id="a4a99ffc-d9a4-4eca-9e49-b85580bdcbe5",
            display_name="Update Google Business Profile Hours",
            description=(
                "Changes the opening hours Google Search and Maps show for a "
                "business: the regular weekly hours, and special hours for "
                "holidays and other dates. Days and dates you don't mention keep "
                "their hours."
            ),
            categories={BlockCategory.MARKETING},
            input_schema=GoogleBusinessProfileUpdateHoursBlock.Input,
            output_schema=GoogleBusinessProfileUpdateHoursBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": _TEST_LOCATION_NAME,
                "special_hours": [{"date": "2026-12-25", "closed": True}],
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("location", TEST_LOCATION)],
            test_mock={
                "_update": lambda *args, **kwargs: (TEST_ACCOUNT, TEST_LOCATION_RAW)
            },
            effect=BlockEffect.EXTERNAL,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        if not (
            input_data.regular_hours
            or input_data.special_hours
            or input_data.remove_special_dates
        ):
            raise BlockInputError(
                "Give the new regular hours, special hours or dates to clear.",
                self.name,
                self.id,
            )
        if input_data.replace_all_regular_hours and not input_data.regular_hours:
            raise BlockInputError(
                "To replace the whole week, give the week's hours in regular_hours.",
                self.name,
                self.id,
            )
        account, raw = await translate_errors(
            self._update(credentials, input_data), self.name, self.id
        )
        yield "location", to_location(account, raw)

    @staticmethod
    async def _update(
        credentials: GoogleCredentials, changes: Input
    ) -> tuple[str, dict[str, Any]]:
        ref = await resolve_location(credentials, changes.location, need_account=False)
        url = f"{INFO_API}/{ref.location}"
        current = await call_business_profile(
            "GET", url, credentials, params={"readMask": "regularHours,specialHours"}
        )
        body, mask = hours_patch(current, changes)
        await call_business_profile(
            "PATCH", url, credentials, params={"updateMask": mask}, body=body
        )
        return ref.account, await _read(url, credentials)


def hours_patch(
    current: dict[str, Any], changes: GoogleBusinessProfileUpdateHoursBlock.Input
) -> tuple[dict[str, Any], str]:
    """The PATCH body and update mask that apply the changes to the current hours."""
    body: dict[str, Any] = {}
    mask: list[str] = []
    if changes.regular_hours:
        periods = merge_regular_hours(
            json_objects(as_dict(current.get("regularHours")).get("periods")),
            changes.regular_hours,
            changes.replace_all_regular_hours,
        )
        if not periods:
            raise BusinessProfileInputError(
                "That leaves no opening hours at all. To show the business as "
                "closed, set its status to CLOSED_TEMPORARILY with Update Google "
                "Business Profile Info."
            )
        body["regularHours"] = {"periods": periods}
        mask.append("regularHours")
    if changes.special_hours or changes.remove_special_dates:
        periods = merge_special_hours(
            json_objects(
                as_dict(current.get("specialHours")).get("specialHourPeriods")
            ),
            changes.special_hours,
            changes.remove_special_dates,
        )
        # A field in the mask but not in the body is cleared.
        if periods:
            body["specialHours"] = {"specialHourPeriods": periods}
        mask.append("specialHours")
    return body, ",".join(mask)


class GoogleBusinessProfileUpdateInfoBlock(Block):
    """Change a location's description, website, phone numbers or open status."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        description: str = SchemaField(
            description="New business description; blank keeps the current one",
            default="",
            max_length=750,
        )
        website: str = SchemaField(
            description="New website link; blank keeps the current one", default=""
        )
        primary_phone: str = SchemaField(
            description="New main phone number, e.g. +1 217-555-0100", default=""
        )
        additional_phones: list[str] = SchemaField(
            description="New extra phone numbers, up to two; empty keeps the current ones",
            default_factory=list,
            advanced=True,
        )
        open_status: Literal["OPEN", "CLOSED_TEMPORARILY"] | None = SchemaField(
            description="Mark the business temporarily closed, or open again",
            default=None,
        )

    class Output(BlockSchemaOutput):
        location: BusinessLocation = SchemaField(
            description="The location as it reads after the change"
        )

    def __init__(self):
        super().__init__(
            id="00a8d00c-30f8-43e7-9a38-958bfc0928d3",
            display_name="Update Google Business Profile Info",
            description=(
                "Changes what Google Search and Maps show about a business: its "
                "description, website, phone numbers, or whether it is open or "
                "temporarily closed. Fields left blank keep their current values."
            ),
            categories={BlockCategory.MARKETING},
            input_schema=GoogleBusinessProfileUpdateInfoBlock.Input,
            output_schema=GoogleBusinessProfileUpdateInfoBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": _TEST_LOCATION_NAME,
                "description": "Fresh bread every morning.",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("location", TEST_LOCATION)],
            test_mock={
                "_update": lambda *args, **kwargs: (TEST_ACCOUNT, TEST_LOCATION_RAW)
            },
            effect=BlockEffect.EXTERNAL,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        account, raw = await translate_errors(
            self._update(credentials, input_data), self.name, self.id
        )
        yield "location", to_location(account, raw)

    @staticmethod
    async def _update(
        credentials: GoogleCredentials, changes: Input
    ) -> tuple[str, dict[str, Any]]:
        ref = await resolve_location(credentials, changes.location, need_account=False)
        url = f"{INFO_API}/{ref.location}"
        current = await call_business_profile(
            "GET", url, credentials, params={"readMask": "phoneNumbers,openInfo"}
        )
        body, mask = info_patch(current, changes)
        await call_business_profile(
            "PATCH", url, credentials, params={"updateMask": mask}, body=body
        )
        return ref.account, await _read(url, credentials)


def info_patch(
    current: dict[str, Any], changes: GoogleBusinessProfileUpdateInfoBlock.Input
) -> tuple[dict[str, Any], str]:
    """The PATCH body and update mask for the fields the user filled in.

    Google takes both phone fields, and the whole open info, or neither: a field
    left out of a masked object is cleared, so the current values fill the gaps.
    """
    body: dict[str, Any] = {}
    if description := changes.description.strip():
        body["profile"] = {"description": description}
    if website := changes.website.strip():
        body["websiteUri"] = website
    extra = [p.strip() for p in changes.additional_phones if p.strip()]
    if len(extra) > 2:
        raise BusinessProfileInputError("Google takes at most two extra phone numbers.")
    if changes.primary_phone.strip() or extra:
        phones = as_dict(current.get("phoneNumbers"))
        body["phoneNumbers"] = {
            "primaryPhone": changes.primary_phone.strip()
            or phones.get("primaryPhone", ""),
            "additionalPhones": extra or phones.get("additionalPhones") or [],
        }
    if changes.open_status:
        body["openInfo"] = {
            **as_dict(current.get("openInfo")),
            "status": changes.open_status,
        }
        body["openInfo"].pop("canReopen", None)
    if not body:
        raise BusinessProfileInputError(
            "Fill in at least one thing to change: the description, website, phone "
            "numbers or open status."
        )
    return body, ",".join(body)


async def _read(url: str, credentials: GoogleCredentials) -> dict[str, Any]:
    return await call_business_profile(
        "GET", url, credentials, params={"readMask": LOCATION_FIELDS}
    )
