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
from backend.data.model import (
    CREDENTIALS_ADAPTER,
    APIKeyCredentials,
    OAuth2Credentials,
)
from backend.data.personal_scope import personal_org_ids
from backend.integrations.providers import canonical_provider
from backend.util.encryption import JSONCryptor

logger = logging.getLogger(__name__)


async def last_saved_tokens(
    user_id: str,
    organization_id: str | None,
    provider: str,
    credential_ids: Collection[str],
) -> dict[str, str]:
    """Connection id to token as last saved, for those of *credential_ids* that are
    *provider*'s and in *organization_id*, or without one in *user_id*'s personal
    organization: whoever owns the connection now, and whether or not it still is
    one. *credential_ids* must be what the backend recorded a box was given, and the
    organization what it recorded for that box, never what a caller asks for.

    One that can't be read is left out, with an error in the log: nobody can say what
    to remove, and the box's other connections go on working. So is one with nothing
    saved any more.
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
    cryptor = JSONCryptor()
    tokens: dict[str, str] = {}
    for row in rows:
        if canonical_provider(row.provider) != provider or not row.encryptedPayload:
            continue
        try:
            saved = CREDENTIALS_ADAPTER.validate_python(
                cryptor.decrypt(row.encryptedPayload)
            )
        except Exception as e:
            logger.error(
                f"Connection #{row.id} can't be read, so its token can't be removed "
                f"from what a box gets back: {type(e).__name__}"
            )
            continue
        if isinstance(saved, OAuth2Credentials):
            tokens[row.id] = saved.access_token.get_secret_value()
        elif isinstance(saved, APIKeyCredentials):
            tokens[row.id] = saved.api_key.get_secret_value()
        # Any other type has no token that `get_provider_token` hands out, so none of
        # it was ever put in. One that gets there needs a branch here too.
    return tokens
