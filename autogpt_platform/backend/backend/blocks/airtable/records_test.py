from unittest.mock import MagicMock, patch

import pytest

from backend.sdk import APIKeyCredentials, SecretStr

from .records import AirtableCreateRecordsBlock


@pytest.mark.asyncio
async def test_create_records_wraps_fields_once():
    block = AirtableCreateRecordsBlock()
    credentials = APIKeyCredentials(provider="airtable", api_key=SecretStr("test"))
    order = {"Name": "Ada", "Amount": 125}
    flat = {"Name": "Ben"}
    named_fields = {"fields": "text"}
    mixed = {"Name": "Cleo", "fields": {"id": "sel123"}}
    inputs = block.Input.model_validate(
        {
            "credentials": credentials.model_dump(include={"id", "provider", "type"}),
            "base_id": "appTestBase",
            "table_id_or_name": "Orders",
            "records": [{"fields": order}, flat, named_fields, mixed],
        }
    )
    response = MagicMock()
    response.json.return_value = {"records": []}
    with patch(
        "backend.blocks.airtable._api.Requests.post", return_value=response
    ) as post:
        await anext(block.run(inputs, credentials=credentials))

    assert post.call_args.kwargs["json"]["records"] == [
        {"fields": order},
        {"fields": flat},
        {"fields": named_fields},
        {"fields": mixed},
    ]
