from datetime import datetime
from typing import Literal, Optional, Self

from prisma.enums import APIKeyPermission
from pydantic import BaseModel, PrivateAttr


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
    # The scope `bound_to` marked as its owner's own personal scope; never
    # serialized.
    _owners_personal_scope: Optional[tuple[str, Optional[str]]] = PrivateAttr(
        default=None
    )

    @property
    def in_owners_personal_scope(self) -> bool:
        """Bound to its owner's own personal org, in its default team, and
        still acting there. True skips the credential's row locks, so a copy
        or a change that moves it to another organization or team reads
        False."""
        return self._owners_personal_scope == (
            self.organization_id,
            self.team_id_restriction,
        )

    def bound_to(
        self,
        organization_id: str,
        team_id: Optional[str],
        *,
        owners_personal_scope: bool,
    ) -> Self:
        """A copy acting in *organization_id* and *team_id*, marked as its
        owner's own personal scope when *owners_personal_scope*. The External
        API's v1 binds each credential this way (`_in_credential_scope` in
        `backend.api.external.middleware`, from
        `backend.api.org_rollout.resolve_credential_scope`)."""
        bound = self.model_copy(
            update={"organization_id": organization_id, "team_id_restriction": team_id}
        )
        bound._owners_personal_scope = (
            (organization_id, team_id) if owners_personal_scope else None
        )
        return bound
