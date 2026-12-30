from typing import Any, Literal

from backend.blocks.hubspot._auth import HubSpotCredentials
from backend.util.request import Requests


async def find_record(
    credentials: HubSpotCredentials,
    object_type: Literal["companies", "contacts"],
    property_name: Literal["domain", "email"],
    value: str,
) -> dict[str, Any]:
    """The first record whose property is *value*; empty when HubSpot has none."""
    if not value.strip():
        # HubSpot refuses a blank value with an error about our JSON.
        raise ValueError(f"Set {property_name} to say which record you mean")
    response = await Requests().post(
        f"https://api.hubapi.com/crm/v3/objects/{object_type}/search",
        headers={
            "Authorization": credentials.auth_header(),
            "Content-Type": "application/json",
        },
        json={
            "filterGroups": [
                {
                    "filters": [
                        {
                            "propertyName": property_name,
                            "operator": "EQ",
                            "value": value,
                        }
                    ]
                }
            ]
        },
    )
    results = response.json()["results"]
    return results[0] if results else {}
