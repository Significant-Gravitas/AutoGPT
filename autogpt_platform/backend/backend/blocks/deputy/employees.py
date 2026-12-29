"""List the people in a Deputy account."""

from typing import Literal

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import Clause, DeputyAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, DeputyCredentials
from ._lookups import Employee, find_location, name_like, query_employees
from ._paging import ListInput, ListOutput, Page, paging_outputs, read_page

TEST_EMPLOYEE = Employee(
    id=2,
    name="Linda Park",
    active=True,
    main_location_id=1,
    main_location="Main Street",
)


class DeputyListEmployeesBlock(Block):
    """Who works for the business."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        name_contains: str = SchemaField(
            default="",
            description="Only people whose name in Deputy contains this",
            advanced=False,
        )
        main_location: str = SchemaField(
            default="",
            description=(
                "Name or ID of a location. Only people based there, not everyone "
                "who can work there"
            ),
            advanced=False,
        )
        status: Literal["active", "archived", "any"] = SchemaField(
            default="active", description="archived: people who have left"
        )

    class Output(ListOutput):
        employees: list[Employee] = SchemaField(description="Sorted by name")

    def __init__(self):
        super().__init__(
            id="fb94aae8-6b38-41b5-ae00-f5ec9a92b12f",
            description=(
                "List the employees in Deputy with their IDs and main location. "
                "Shows only the people the connected person may see in Deputy, "
                "and no pay or personal details."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyListEmployeesBlock.Input,
            output_schema=DeputyListEmployeesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("employees", [TEST_EMPLOYEE]), ("has_more", False)],
            test_mock={"list_employees": lambda *args: Page(rows=[TEST_EMPLOYEE])},
            effect=BlockEffect.READ,
            display_name="List Deputy Employees",
        )

    @staticmethod
    async def list_employees(
        credentials: DeputyCredentials, input_data: Input
    ) -> Page[Employee]:
        api = DeputyAPI(credentials)
        where: list[Clause] = []
        if name := input_data.name_contains.strip():
            where.append(name_like(name))
        if input_data.main_location.strip():
            location = await find_location(api, input_data.main_location)
            where.append(("Company", "eq", location.id))
        status = input_data.status
        if status != "any":
            where.append(("Active", "eq", status == "active"))
        return await read_page(
            lambda start: query_employees(api, where, start),
            input_data.limit,
            input_data.offset,
            lambda person: status == "any" or person.active == (status == "active"),
        )

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        page = await self.list_employees(credentials, input_data)
        yield "employees", page.rows
        async for output in paging_outputs(page):
            yield output
