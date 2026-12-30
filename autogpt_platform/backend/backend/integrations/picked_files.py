"""To whom a workflow shows a file somebody picked in it.

A file picked into a step, or as the default of a file input, carries the id of the
sign-in it was picked with (``_credentials_id``), and a run opens it with that. So it is
shown to whoever may run with that sign-in: its person and, once it was given to a team or
the organization, everyone who may use it there. Anyone else sees the field empty, and
picks a file of their own."""

import logging
from collections.abc import Iterable

from backend.data.db_accessors import shared_credential_access_db
from backend.data.team_expert_call import a_teams_expert_asks
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.exceptions import PickedFilesUnavailableError

logger = logging.getLogger(__name__)
_manager = IntegrationCredentialsManager()


async def listed_sign_ins(
    user_id: str, organization_id: str | None, credential_ids: Iterable[str]
) -> frozenset[str]:
    """`usable_sign_ins` for a list or an entry, from which nobody saves the workflow:
    it shows the fields empty, rather than fail, when they can't be checked."""
    try:
        return await usable_sign_ins(user_id, organization_id, credential_ids)
    except PickedFilesUnavailableError:
        logger.exception("Picked files show empty: their sign-ins can't be checked")
        return frozenset()


async def usable_sign_ins(
    user_id: str,
    organization_id: str | None,
    credential_ids: Iterable[str],
    manager: IntegrationCredentialsManager = _manager,
) -> frozenset[str]:
    """Those of *credential_ids* that a run of *user_id* in *organization_id* (None:
    their personal one) could use, as `run_credentials` finds them. None for a team's
    expert, who runs with what it was granted. AutoGPT's own keys are nobody's.

    Raises:
        PickedFilesUnavailableError: they can't be checked now. Whoever opens the
            workflow to save it again, or saves it, must not take that for a no.
    """
    wanted = {id for id in credential_ids if not is_system_credential(id)}
    if not wanted or a_teams_expert_asks():
        return frozenset()
    try:
        stored = await manager.scoped(organization_id).store.get_all_creds(user_id)
        own = frozenset(wanted & {credential.id for credential in stored})
        others = sorted(wanted - own)
        if organization_id is None or not others:
            return own
        shared = await shared_credential_access_db().usable_shared_credential_ids(
            user_id, organization_id, others
        )
    except Exception as error:
        raise PickedFilesUnavailableError() from error
    return own | frozenset(shared)
