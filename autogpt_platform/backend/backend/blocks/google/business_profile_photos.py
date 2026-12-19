import base64
import binascii
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField
from backend.util.file import parse_data_uri, store_media_file
from backend.util.type import MediaFileType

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
    UNREADABLE_REPLY,
    V4_API,
    BusinessProfileError,
    BusinessProfileInputError,
    as_dict,
    call_business_profile,
    resolve_location,
    upload_media_bytes,
)
from ._business_profile_models import translate_errors
from .business_profile_locations import LOCATION_INPUT_DESCRIPTION
from .business_profile_posts import TEST_LOCATION

PhotoCategory = Literal[
    "ADDITIONAL",
    "COVER",
    "PROFILE",
    "LOGO",
    "EXTERIOR",
    "INTERIOR",
    "PRODUCT",
    "AT_WORK",
    "FOOD_AND_DRINK",
    "MENU",
    "COMMON_AREA",
    "ROOMS",
    "TEAMS",
]
# How a JPG and a PNG file start. A link's file name can say anything.
_PHOTO_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
)


class BusinessPhoto(BaseModel):
    """A photo on a location's Business Profile."""

    photo: str = Field(description="The photo's name on Google")
    url: str = Field(default="", description="Where Google shows the photo")
    category: str = Field(default="", description="Where it appears, e.g. EXTERIOR")


class GoogleBusinessProfileAddPhotoBlock(Block):
    """Add a photo to a location's Business Profile."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        photo: MediaFileType = SchemaField(
            description="The photo: a JPG or PNG file or link, 10 KB to 5 MB"
        )
        category: PhotoCategory = SchemaField(
            description="Where it appears, e.g. EXTERIOR, INTERIOR, PRODUCT or LOGO",
            default="ADDITIONAL",
        )
        description: str = SchemaField(
            description="A caption; Google ignores it on a cover photo",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        photo: BusinessPhoto = SchemaField(description="The photo as Google saved it")

    def __init__(self):
        super().__init__(
            id="78945807-c207-449f-aca6-9064cd7b6dd6",
            display_name="Add Google Business Profile Photo",
            description=(
                "Adds a photo to a business's Google profile on Search and Maps, "
                "as its logo, cover, or a photo of the outside, inside, products, "
                "food, team and more."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.MULTIMEDIA},
            input_schema=GoogleBusinessProfileAddPhotoBlock.Input,
            output_schema=GoogleBusinessProfileAddPhotoBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": TEST_LOCATION,
                "photo": "https://example.com/storefront.jpg",
                "category": "EXTERIOR",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "photo",
                    BusinessPhoto(
                        photo=f"{TEST_LOCATION}/media/AF1Qip",
                        url="https://lh3.googleusercontent.com/p/AF1Qip",
                        category="EXTERIOR",
                    ),
                )
            ],
            test_mock={
                "_read_photo": lambda *args, **kwargs: (b"\xff\xd8\xff", "image/jpeg"),
                "_upload": lambda *args, **kwargs: {
                    "name": f"{TEST_LOCATION}/media/AF1Qip",
                    "googleUrl": "https://lh3.googleusercontent.com/p/AF1Qip",
                    "locationAssociation": {"category": "EXTERIOR"},
                },
            },
            effect=BlockEffect.EXTERNAL,
            is_irreversible_action=True,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GoogleCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        data, content_type = await translate_errors(
            self._read_photo(input_data.photo, execution_context), self.name, self.id
        )
        raw = await translate_errors(
            self._upload(credentials, input_data, data, content_type),
            self.name,
            self.id,
        )
        yield "photo", BusinessPhoto(
            photo=str(raw.get("name") or ""),
            url=str(raw.get("googleUrl") or ""),
            category=str(as_dict(raw.get("locationAssociation")).get("category") or ""),
        )

    @staticmethod
    async def _read_photo(
        photo: MediaFileType, execution_context: ExecutionContext
    ) -> tuple[bytes, str]:
        data_uri = await store_media_file(
            file=photo,
            execution_context=execution_context,
            return_format="for_external_api",
        )
        parsed = parse_data_uri(data_uri)
        try:
            data = base64.b64decode(parsed[1], validate=True) if parsed else b""
        except (binascii.Error, ValueError):
            raise BusinessProfileInputError("The photo couldn't be read.") from None
        kind = photo_type(data)
        if kind is None:
            raise BusinessProfileInputError("Google takes JPG and PNG photos only.")
        return data, kind

    @staticmethod
    async def _upload(
        credentials: GoogleCredentials, query: Input, data: bytes, content_type: str
    ) -> dict[str, Any]:
        ref = await resolve_location(credentials, query.location, need_account=True)
        media_url = f"{V4_API}/{ref.full_name}/media"
        slot = await call_business_profile(
            "POST", f"{media_url}:startUpload", credentials, body={}
        )
        resource = str(slot.get("resourceName") or "")
        if not resource:
            raise BusinessProfileError(
                200, "Google gave no upload slot", UNREADABLE_REPLY
            )
        await upload_media_bytes(resource, data, content_type, credentials)
        body: dict[str, Any] = {
            "mediaFormat": "PHOTO",
            "locationAssociation": {"category": query.category},
            "dataRef": {"resourceName": resource},
        }
        if query.description.strip() and query.category != "COVER":
            body["description"] = query.description.strip()
        return await call_business_profile("POST", media_url, credentials, body=body)


def photo_type(data: bytes) -> str | None:
    """The photo's media type, read from how the file starts."""
    return next(
        (kind for start, kind in _PHOTO_SIGNATURES if data.startswith(start)),
        None,
    )
