"""The tokens of connections a box was given, read only to remove them from what
comes back to it.

A separate read on purpose. What a box may use is `get_provider_token`'s to say,
which asks for the owner, their grants and an active connection. This asks for none
of those, so nothing it returns may ever go into a request: the one caller
(`backend.copilot.swap_credentials`) hands it on as ``scrub_only``.
"""

import logging
from collections.abc import Collection

from backend.data.db import prisma
from backend.data.personal_scope import personal_org_ids
from backend.data.saved_credentials import saved_tokens

logger = logging.getLogger(__name__)


async def last_saved_tokens(
    user_id: str,
    organization_id: str | None,
    provider: str,
    credential_ids: Collection[str],
) -> dict[str, str | None]:
    """Connection id to token as last saved, for those of *credential_ids* that are
    *provider*'s and in *organization_id*, or without one in *user_id*'s personal
    organization: whoever owns the connection now, and whether or not it still is
    one. *credential_ids* must be what the backend recorded a box was given, and the
    organization what it recorded for that box, never what a caller asks for.

    None for one that can't be read, with an error in the log: nobody can say what to
    remove. One with nothing saved any more is left out.
    """
    organization_ids = (
        [organization_id] if organization_id else await personal_org_ids(user_id)
    )
    rows = await prisma.integrationcredential.find_many(
        where={
            "id": {"in": sorted(credential_ids)},
            "organizationId": {"in": organization_ids},
        }
    )
    tokens: dict[str, str | None] = {}
    for id, token, why_not in saved_tokens(rows, provider):
        if token is None:
            logger.error(
                f"Connection #{id} can't be read, so its token can't be removed "
                f"from what a box gets back: {why_not}"
            )
        tokens[id] = token
    return tokens
