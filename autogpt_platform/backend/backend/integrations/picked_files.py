"""To whom a workflow shows a file somebody picked in it.

A file picked into a step, or as the default of a file input, carries the id of the
sign-in it was picked with (``_credentials_id``), and a run opens it with that. So it is
shown to whoever may run with that sign-in: its person and, once it was given to a team or
the organization, everyone who may use it there. Anyone else sees the field empty, and
picks a file of their own."""

import asyncio
import logging
from collections.abc import Iterable

from backend.data.db_accessors import shared_credential_access_db
from backend.integrations.credential_scope import acting_team_expert
from backend.integrations.creds_manager import IntegrationCredentialsManager

logger = logging.getLogger(__name__)
_manager = IntegrationCredentialsManager()


async def shown_sign_ins(
    user_id: str, organization_id: str | None, credential_ids: Iterable[str]
) -> frozenset[str]:
    """`usable_sign_ins` for a read, which shows a file's field empty when they can't
    be checked."""
    try:
        return await usable_sign_ins(user_id, organization_id, credential_ids)
    except Exception:
        logger.exception(f"Could not read which picked files user #{user_id} may use")
        return frozenset()


async def usable_sign_ins(
    user_id: str,
    organization_id: str | None,
    credential_ids: Iterable[str],
    manager: IntegrationCredentialsManager = _manager,
) -> frozenset[str]:
    """Those of *credential_ids* that a run of *user_id* in *organization_id* (None:
    their personal one) could use, as `run_credentials` finds them. None for a team's
    expert, who runs with what it was granted."""
    wanted = frozenset(credential_ids)
    if not wanted or acting_team_expert() is not None:
        return frozenset()
    stored = await manager.scoped(organization_id).store.get_all_creds(user_id)
    own = wanted & {credential.id for credential in stored}
    others = sorted(wanted - own)
    if organization_id is None or not others:
        return own
    shared = await asyncio.gather(
        *(
            shared_credential_access_db().get_usable_shared_credential(
                user_id, organization_id, credential_id
            )
            for credential_id in others
        )
    )
    return own | {
        credential_id for credential_id, found in zip(others, shared) if found
    }
