"""Find and add Jobber clients and their service addresses (properties)."""

import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import JobberAPI, JobberError
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    JobberCredentials,
    JobberCredentialsInput,
    jobber_credentials_field,
)
from ._records import (
    CLIENT_FIELDS,
    PAGE_INFO,
    PROPERTY_FIELDS,
    JobberClient,
    JobberProperty,
    Page,
    last_page,
    parse,
)

MAX_PAGE_SIZE = 100
# National numbers have 9 digits in some of Jobber's countries and 10 in others.
_NATIONAL_DIGITS = 9
# The country codes of two and three digits, none of which starts another:
# https://www.itu.int/pub/T-SP-E.164D. "+44 (0)20" keeps the zero after the code.
_COUNTRY_CODE = re.compile(
    r"(?:2[07]|3[0-469]|4[013-9]|5[1-8]|6[0-6]|8[1246]|9[0-58]"
    r"|(?:2[1-69]|3[578]|42|5[09]|6[7-9]|8[057-9]|9[679])\d)0?"
)

_TEST_CLIENT = JobberClient(
    id="Z2lkOi8vSm9iYmVyL0NsaWVudC8x",
    name="Sam Patel",
    email="sam@example.com",
    phone="555-0100",
    url="https://secure.getjobber.com/clients/1",
)
_TEST_PROPERTY = JobberProperty(
    id="Z2lkOi8vSm9iYmVyL1Byb3BlcnR5LzE=",
    address="123 Main St, Tulsa, OK 74103",
    street1="123 Main St",
    city="Tulsa",
    province="OK",
    postal_code="74103",
    url="https://secure.getjobber.com/properties/1",
)


class PageInput(BlockSchemaInput):
    credentials: JobberCredentialsInput = jobber_credentials_field()
    page_size: int = SchemaField(
        default=20, ge=1, le=MAX_PAGE_SIZE, description="Most records to return"
    )
    cursor: str = SchemaField(
        default="",
        description="next_cursor from an earlier run of this block, for the next page",
        advanced=True,
    )

    def page(self) -> dict[str, object]:
        return {"first": self.page_size, "after": self.cursor or None}


def not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Must not be blank.")
    return value


class ClientPageInput(PageInput):
    client_id: str = SchemaField(
        description="Client ID from Find Jobber Clients or Create Jobber Client",
        min_length=1,
    )

    _client_id_not_blank = field_validator("client_id")(not_blank)


class PageOutput(BlockSchemaOutput):
    next_cursor: str = SchemaField(
        description="Pass as cursor for the next page; empty on the last page",
        default="",
    )


class AddressInput(BlockSchemaInput):
    street: str = SchemaField(default="", description="Street address of the service")
    unit: str = SchemaField(default="", description="Apartment, unit or suite")
    city: str = SchemaField(default="", description="City")
    province: str = SchemaField(default="", description="State or province")
    postal_code: str = SchemaField(default="", description="ZIP or postal code")
    country: str = SchemaField(default="", description="Country, e.g. US")

    def address(self) -> dict[str, str]:
        fields = {
            "street1": self.street,
            "street2": self.unit,
            "city": self.city,
            "province": self.province,
            "postalCode": self.postal_code,
            "country": self.country,
        }
        return {key: value.strip() for key, value in fields.items() if value.strip()}


class JobberSearchClientsBlock(Block):
    """Find clients by name, email, phone or address."""

    class Input(PageInput):
        search: str = SchemaField(
            description="Name, email, phone number or address to look for",
            min_length=1,
        )

        _search_not_blank = field_validator("search")(not_blank)

    class Output(PageOutput):
        clients: list[JobberClient] = SchemaField(
            description="Matching clients, with contact details and links",
            default_factory=list,
        )
        client_id: str = SchemaField(
            description="The ID when exactly one active client matches",
            default="",
        )

    def __init__(self):
        super().__init__(
            id="82dfc643-94a5-47fe-85fd-97b87bae7cf3",
            description=(
                "Find Jobber clients by name, email, phone or address, to see "
                "whether a caller is already a client before adding them."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberSearchClientsBlock.Input,
            output_schema=JobberSearchClientsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "Patel"},
            test_output=[
                ("clients", [_TEST_CLIENT]),
                ("client_id", _TEST_CLIENT.id),
            ],
            test_mock={
                "search_clients": lambda credentials, search, page: last_page(
                    [_TEST_CLIENT]
                )
            },
            effect=BlockEffect.READ,
            display_name="Find Jobber Clients",
        )

    @staticmethod
    async def search_clients(
        credentials: JobberCredentials, search: str, page: dict[str, object]
    ) -> Page[JobberClient]:
        data = await JobberAPI(credentials.access_token).read(
            f"""query FindClients($search: String!, $first: Int!, $after: String) {{
              clients(searchTerm: $search, first: $first, after: $after) {{
                nodes {{ {CLIENT_FIELDS} }}
                {PAGE_INFO}
              }}
            }}""",
            {"search": search, **page},
        )
        return parse(Page[JobberClient], data.get("clients"))

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.search_clients(
            credentials, input_data.search.strip(), input_data.page()
        )
        yield "clients", found.nodes
        active = [client for client in found.nodes if not client.is_archived]
        if not input_data.cursor and not found.next_cursor and len(active) == 1:
            yield "client_id", active[0].id
        if found.next_cursor:
            yield "next_cursor", found.next_cursor


class JobberCreateClientBlock(Block):
    """Add a client, with their service address, unless they are already there."""

    class Input(AddressInput):
        credentials: JobberCredentialsInput = jobber_credentials_field()
        first_name: str = SchemaField(default="", description="First name")
        last_name: str = SchemaField(default="", description="Last name")
        company_name: str = SchemaField(
            default="", description="Company name, for a business client"
        )
        email: str = SchemaField(default="", description="Email address")
        phone: str = SchemaField(default="", description="Phone number")

        @model_validator(mode="after")
        def _named_and_reachable(self):
            names = (self.first_name, self.last_name, self.company_name)
            if not any(name.strip() for name in names):
                raise ValueError("Give the client's name or company name.")
            if not (self.email.strip() or self.phone.strip()):
                raise ValueError("Give the client's email or phone number.")
            return self

    class Output(BlockSchemaOutput):
        client_id: str = SchemaField(description="ID of the client")
        client_url: str = SchemaField(description="The client's page in Jobber")
        created: bool = SchemaField(
            description=(
                "False when a client with this email or phone already existed, "
                "and was returned instead of adding a duplicate"
            )
        )
        property_id: str = SchemaField(
            description=(
                "ID of the service address given. For a client already in "
                "Jobber, that is the matching property they have, or one added "
                "to them when the address is new. Left out when no street is "
                "given."
            ),
            default="",
        )

    def __init__(self):
        super().__init__(
            id="be0c2d23-f141-4197-a5ff-847695193575",
            description=(
                "Add a client to Jobber, with their service address as a "
                "property. It first looks for an active client with the same "
                "email or phone, and returns that one instead of adding a "
                "duplicate. It adds the address to them if they lack it, and "
                "leaves their name and contact details as they are. The match is "
                "on the email or phone given, which nobody has confirmed is theirs."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberCreateClientBlock.Input,
            output_schema=JobberCreateClientBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "first_name": "Sam",
                "last_name": "Patel",
                "phone": "555-0100",
                "street": "123 Main St",
                "city": "Tulsa",
            },
            test_output=[
                ("client_id", _TEST_CLIENT.id),
                ("client_url", _TEST_CLIENT.url),
                ("created", True),
                ("property_id", _TEST_PROPERTY.id),
            ],
            test_mock={
                "find_existing": lambda credentials, email, phone: None,
                "create_client": lambda credentials, client: _NewClient(
                    id=_TEST_CLIENT.id,
                    url=_TEST_CLIENT.url,
                    property_ids=[_TEST_PROPERTY.id],
                ),
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Jobber Client",
        )

    @staticmethod
    async def find_existing(
        credentials: JobberCredentials, email: str, phone: str
    ) -> "_NewClient | None":
        api = JobberAPI(credentials.access_token)
        # Jobber may store a number formatted differently from the one given,
        # so a phone is also searched for by its digits alone.
        terms = dict.fromkeys(term for term in (email, phone, _digits(phone)) if term)
        # Jobber's search takes several seconds to include a new client, so
        # clients added in the last few minutes are listed beside each search.
        since = datetime.now(timezone.utc) - timedelta(minutes=2)
        by_email: dict[str, _Candidate] = {}
        by_phone: dict[str, _Candidate] = {}
        for term in terms:
            data = await api.read(
                """query FindDuplicate($search: String!, $since: ISO8601DateTime!) {
                  clients(searchTerm: $search, first: 20, filter: { isArchived: false }) {
                    nodes { ...Candidate }
                  }
                  recent: clients(
                    first: 20, filter: { isArchived: false, createdAt: { after: $since } }
                  ) { nodes { ...Candidate } }
                }
                fragment Candidate on Client {
                  id jobberWebUri emails { address } phones { number }
                  clientProperties(first: 2) { nodes { id } }
                }""",
                {"search": term, "since": since.isoformat(timespec="seconds")},
            )
            found = parse(_Duplicates, data)
            for client in found.clients.nodes + found.recent.nodes:
                if email and _same_email(email, client):
                    by_email[client.id] = client
                if phone and _same_phone(phone, client):
                    by_phone[client.id] = client
        # People in one household or office can share a phone or email, so the
        # client with both is the one meant.
        both = [client for id, client in by_email.items() if id in by_phone]
        same = both or list({**by_email, **by_phone}.values())
        if len(same) > 1:
            raise JobberError(
                f"Jobber has {len(same)} active clients with this email or "
                "phone. Find the right one with Find Jobber Clients, then use "
                "their client ID to add the property or request.",
                422,
            )
        return same[0].as_new_client() if same else None

    @staticmethod
    async def create_client(
        credentials: JobberCredentials, client: dict[str, object]
    ) -> "_NewClient":
        payload = await JobberAPI(credentials.access_token).write(
            """mutation CreateClient($input: ClientCreateInput!) {
              clientCreate(input: $input) {
                client { id jobberWebUri clientProperties(first: 2) { nodes { id } } }
                userErrors { message path }
              }
            }""",
            {"input": client},
            "clientCreate",
        )
        return parse(_Candidate, payload.get("client"), write=True).as_new_client()

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        email, phone = input_data.email.strip(), input_data.phone.strip()
        existing = await self.find_existing(credentials, email, phone)
        client = existing or await self.create_client(
            credentials, _client_input(input_data, email, phone)
        )
        address = input_data.address()
        property_id = ""
        if address.get("street1"):
            if existing:
                property_id = await self._existing_clients_property(
                    credentials, client.id, address
                )
            elif len(client.property_ids) == 1:
                property_id = client.property_ids[0]
        yield "client_id", client.id
        yield "client_url", client.url
        yield "created", existing is None
        if property_id:
            yield "property_id", property_id

    async def _existing_clients_property(
        self, credentials: JobberCredentials, client_id: str, address: dict[str, str]
    ) -> str:
        """The client's property at this address, added if they have none."""
        place = await _find_place(
            self.list_properties, credentials, client_id, address
        ) or await self.create_property(credentials, client_id, address)
        return place.id

    @staticmethod
    async def list_properties(
        credentials: JobberCredentials, client_id: str, page: dict[str, object]
    ) -> Page[JobberProperty]:
        return await JobberListClientPropertiesBlock.list_properties(
            credentials, client_id, page
        )

    @staticmethod
    async def create_property(
        credentials: JobberCredentials, client_id: str, address: dict[str, str]
    ) -> JobberProperty:
        return await JobberCreatePropertyBlock.create_property(
            credentials, client_id, address
        )


class JobberListClientPropertiesBlock(Block):
    """List a client's service addresses."""

    class Input(ClientPageInput):
        pass

    class Output(PageOutput):
        properties: list[JobberProperty] = SchemaField(
            description="The client's service addresses", default_factory=list
        )
        property_id: str = SchemaField(
            description="The ID when the client has exactly one property",
            default="",
        )

    def __init__(self):
        super().__init__(
            id="f7bc3fb1-7dc3-421e-90e6-344624f71b79",
            description=(
                "List a Jobber client's service addresses (properties), to pick "
                "the one a request or job is for."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberListClientPropertiesBlock.Input,
            output_schema=JobberListClientPropertiesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "client_id": _TEST_CLIENT.id,
            },
            test_output=[
                ("properties", [_TEST_PROPERTY]),
                ("property_id", _TEST_PROPERTY.id),
            ],
            test_mock={
                "list_properties": lambda credentials, client_id, page: last_page(
                    [_TEST_PROPERTY]
                )
            },
            effect=BlockEffect.READ,
            display_name="List Jobber Client Properties",
        )

    @staticmethod
    async def list_properties(
        credentials: JobberCredentials, client_id: str, page: dict[str, object]
    ) -> Page[JobberProperty]:
        data = await JobberAPI(credentials.access_token).read(
            f"""query ClientProperties($clientId: EncodedId!, $first: Int!, $after: String) {{
              client(id: $clientId) {{
                clientProperties(first: $first, after: $after) {{
                  nodes {{ {PROPERTY_FIELDS} }}
                  {PAGE_INFO}
                }}
              }}
            }}""",
            {"clientId": client_id, **page},
        )
        return parse(Page[JobberProperty], client_field(data, "clientProperties"))

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_properties(
            credentials, input_data.client_id.strip(), input_data.page()
        )
        yield "properties", found.nodes
        if not input_data.cursor and not found.next_cursor and len(found.nodes) == 1:
            yield "property_id", found.nodes[0].id
        if found.next_cursor:
            yield "next_cursor", found.next_cursor


class JobberCreatePropertyBlock(Block):
    """Add a service address to a client, unless the client already has it."""

    class Input(AddressInput):
        credentials: JobberCredentialsInput = jobber_credentials_field()
        client_id: str = SchemaField(
            description="Client ID from Find Jobber Clients or Create Jobber Client",
            min_length=1,
        )
        street: str = SchemaField(
            description="Street address of the service", min_length=1
        )

        _required_not_blank = field_validator("client_id", "street")(not_blank)

    class Output(BlockSchemaOutput):
        service_address: JobberProperty = SchemaField(
            description="The property, with its address and link"
        )
        property_id: str = SchemaField(description="ID of the property")
        created: bool = SchemaField(
            description=(
                "False when the client already had this address, which was "
                "returned instead of adding a duplicate"
            )
        )

    def __init__(self):
        super().__init__(
            id="81ef273b-d74d-48a5-959a-296c447bacbc",
            description=(
                "Add a service address (property) to an existing Jobber client. "
                "An address the client already has is returned instead of being "
                "added twice."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberCreatePropertyBlock.Input,
            output_schema=JobberCreatePropertyBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "client_id": _TEST_CLIENT.id,
                "street": "123 Main St",
                "city": "Tulsa",
                "province": "OK",
                "postal_code": "74103",
            },
            test_output=[
                ("service_address", _TEST_PROPERTY),
                ("property_id", _TEST_PROPERTY.id),
                ("created", True),
            ],
            test_mock={
                "list_properties": lambda credentials, client_id, page: last_page([]),
                "create_property": lambda credentials, client_id, address: (
                    _TEST_PROPERTY
                ),
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Add Jobber Property",
        )

    @staticmethod
    async def list_properties(
        credentials: JobberCredentials, client_id: str, page: dict[str, object]
    ) -> Page[JobberProperty]:
        return await JobberListClientPropertiesBlock.list_properties(
            credentials, client_id, page
        )

    @staticmethod
    async def create_property(
        credentials: JobberCredentials, client_id: str, address: dict[str, str]
    ) -> JobberProperty:
        payload = await JobberAPI(credentials.access_token).write(
            f"""mutation CreateProperty($clientId: EncodedId!, $input: PropertyCreateInput!) {{
              propertyCreate(clientId: $clientId, input: $input) {{
                properties {{ {PROPERTY_FIELDS} }}
                userErrors {{ message path }}
              }}
            }}""",
            {"clientId": client_id, "input": {"properties": [{"address": address}]}},
            "propertyCreate",
        )
        created = parse(_CreatedProperties, payload, write=True).properties
        if not created:
            raise JobberError("Jobber did not add the property.", 422)
        return created[0]

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        client_id = input_data.client_id.strip()
        address = input_data.address()
        match = await _find_place(self.list_properties, credentials, client_id, address)
        place = match or await self.create_property(credentials, client_id, address)
        yield "service_address", place
        yield "property_id", place.id
        yield "created", match is None


async def _find_place(
    list_properties: Callable[
        [JobberCredentials, str, dict[str, object]], Awaitable[Page[JobberProperty]]
    ],
    credentials: JobberCredentials,
    client_id: str,
    address: dict[str, str],
) -> JobberProperty | None:
    """The client's property at this address, looking through every page.

    Their only property on that street counts when nothing tells it apart from
    the address given; with several, the caller has to say which."""
    possible: list[JobberProperty] = []
    cursor = None
    while True:
        places = await list_properties(
            credentials, client_id, {"first": MAX_PAGE_SIZE, "after": cursor}
        )
        for place in places.nodes:
            same = place.same_place(
                address.get("street1", ""),
                address.get("street2", ""),
                address.get("postalCode", ""),
                address.get("city", ""),
            )
            if same:
                return place
            if same is None:
                possible.append(place)
        if not places.next_cursor or places.next_cursor == cursor:
            break
        cursor = places.next_cursor
    if len(possible) > 1:
        raise JobberError(
            f"This client has {len(possible)} properties that could be "
            f"{address.get('street1', '')}. Give both the city and postal code, "
            "or pick one with List Jobber Client Properties.",
            422,
        )
    return possible[0] if possible else None


class _ClientReply(BaseModel):
    client: dict[str, object] | None


def client_field(data: dict[str, object], field: str) -> object:
    """`client.<field>` from a reply, or an error when Jobber has no such client."""
    client = parse(_ClientReply, data).client
    if client is None:
        raise JobberError(
            "Jobber has no client with that ID in this account. Find the client "
            "with Find Jobber Clients first.",
            404,
        )
    return client.get(field)


class _NewClient(BaseModel):
    id: str
    url: str
    property_ids: list[str]


class _Email(BaseModel):
    address: str = ""


class _Phone(BaseModel):
    number: str = ""


class _PropertyId(BaseModel):
    id: str


class _PropertyIds(BaseModel):
    nodes: list[_PropertyId]


class _Candidate(BaseModel):
    id: str = Field(min_length=1)
    url: str = Field(alias="jobberWebUri")
    emails: list[_Email] = Field(default_factory=list)
    phones: list[_Phone] = Field(default_factory=list)
    properties: _PropertyIds = Field(alias="clientProperties")

    def as_new_client(self) -> _NewClient:
        return _NewClient(
            id=self.id,
            url=self.url,
            property_ids=[node.id for node in self.properties.nodes],
        )


class _Candidates(BaseModel):
    nodes: list[_Candidate]


class _Duplicates(BaseModel):
    clients: _Candidates
    recent: _Candidates


class _CreatedProperties(BaseModel):
    properties: list[JobberProperty]


def _same_email(email: str, client: _Candidate) -> bool:
    return any(e.address.strip().lower() == email.lower() for e in client.emails)


def _same_phone(phone: str, client: _Candidate) -> bool:
    return any(_same_number(phone, p.number) for p in client.phones)


def _same_number(phone: str, other: str) -> bool:
    """Whether two numbers match when one may lack its country code: the 1 of the
    US and Canada, or one that a leading zero stands in for, as in
    "+44 20 7946 0958" and "020 7946 0958"."""
    given, stored = _whole_number(phone), _whole_number(other)
    if given == stored:
        return bool(given)
    full, local = sorted((given, stored), key=lambda number: number.startswith("0"))
    national = local.removeprefix("0")
    code = full.removesuffix(national)
    return (
        local.startswith("0")
        and len(national) >= _NATIONAL_DIGITS
        and code != full
        and _COUNTRY_CODE.fullmatch(code) is not None
    )


def _whole_number(phone: str) -> str:
    digits = re.sub(r"\D", "", phone).removeprefix("00")
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def _digits(phone: str) -> str:
    # The last ten digits, so searching for "+1 (555) 010-0100" finds "555-010-0100".
    return re.sub(r"\D", "", phone)[-10:]


def _client_input(
    data: JobberCreateClientBlock.Input, email: str, phone: str
) -> dict[str, object]:
    client: dict[str, object] = {
        key: value.strip()
        for key, value in (
            ("firstName", data.first_name),
            ("lastName", data.last_name),
            ("companyName", data.company_name),
        )
        if value.strip()
    }
    if data.company_name.strip() and not (
        data.first_name.strip() or data.last_name.strip()
    ):
        client["isCompany"] = True
    if email:
        client["emails"] = [{"address": email, "description": "MAIN", "primary": True}]
    if phone:
        client["phones"] = [{"number": phone, "description": "MAIN", "primary": True}]
    address = data.address()
    if address.get("street1"):
        client["properties"] = [{"address": address}]
    return client
