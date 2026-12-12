from datetime import datetime
from typing import Literal, Optional

from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema


class APIAuthorizationInfo(BaseModel):
    user_id: str
    scopes: list[APIKeyPermission]
    type: Literal["oauth", "api_key"]
    created_at: datetime
    expires_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    revoked_at: Optional[datetime] = None
    organization_id: Optional[str] = None
    # When set, actions authorized by this principal are pinned to this
    # team within ``organization_id`` (API keys minted with a team scope).
    team_id_restriction: Optional[str] = None
    # Set by the External API as it binds the credential to the scope it
    # acts in (`backend.api.org_rollout.resolve_credential_scope`); never
    # serialized, so it is False wherever it wasn't bound this request.
    in_owners_personal_scope: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description="Bound to its owner's own personal org, in its default team.",
    )
