from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.hubspot._auth import (
    CONTACT_SCOPES,
    HubSpotCredentials,
    HubSpotCredentialsField,
    HubSpotCredentialsInput,
)
from backend.blocks.hubspot._search import find_record
from backend.data.model import SchemaField
from backend.util.request import Requests


class HubSpotContactBlock(Block):
    class Input(BlockSchemaInput):
        credentials: HubSpotCredentialsInput = HubSpotCredentialsField(CONTACT_SCOPES)
        operation: str = SchemaField(
            description="Operation to perform (create, update, get)", default="get"
        )
        contact_data: dict = SchemaField(
            description="Contact data for create/update operations",
            default_factory=dict,
        )
        email: str = SchemaField(
            description="Email address for get/update operations", default=""
        )

    class Output(BlockSchemaOutput):
        contact: dict = SchemaField(description="Contact information")
        status: str = SchemaField(
            description="created, retrieved, updated, or contact_not_found"
        )

    def __init__(self):
        super().__init__(
            id="5267326e-c4c1-4016-9f54-4e72ad02f813",
            description="Manages HubSpot contacts - create, update, and retrieve contact information",
            categories={BlockCategory.CRM},
            input_schema=HubSpotContactBlock.Input,
            output_schema=HubSpotContactBlock.Output,
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    async def run(
        self, input_data: Input, *, credentials: HubSpotCredentials, **kwargs
    ) -> BlockOutput:
        base_url = "https://api.hubapi.com/crm/v3/objects/contacts"
        headers = {
            "Authorization": credentials.auth_header(),
            "Content-Type": "application/json",
        }

        if input_data.operation == "create":
            response = await Requests().post(
                base_url, headers=headers, json={"properties": input_data.contact_data}
            )
            result = response.json()
            yield "contact", result
            yield "status", "created"

        elif input_data.operation == "get":
            contact = await find_record(
                credentials, "contacts", "email", input_data.email
            )
            yield "contact", contact
            yield "status", "retrieved" if contact else "contact_not_found"

        elif input_data.operation == "update":
            contact = await find_record(
                credentials, "contacts", "email", input_data.email
            )
            if contact:
                response = await Requests().patch(
                    f"{base_url}/{contact['id']}",
                    headers=headers,
                    json={"properties": input_data.contact_data},
                )
                result = response.json()
                yield "contact", result
                yield "status", "updated"
            else:
                yield "contact", {}
                yield "status", "contact_not_found"
