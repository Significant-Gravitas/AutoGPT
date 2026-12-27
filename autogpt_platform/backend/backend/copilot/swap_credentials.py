"""What the credential swap proxy asks the backend: bindings and values.

The proxy (``autogpt_platform/swap_proxy``) is a separate service with no
database access and no encryption key.  Every box egresses through it; when a
request carries a placeholder (``hsurr:github:<credential id>``) it asks here
for the value, naming the user the connection belongs to, the host the request
is going to and the box asking (its proxy credential).  The answer is only
what that box was granted, and only if the credential is bound to that host,
so the binding is enforced on this side of the wire as well as on the proxy's.

Lookup, OAuth refresh and cache invalidation are ``get_provider_token``'s, the
same path that fills ``GH_TOKEN`` today: there is no second store.

A credential's name is its provider slug, and its hosts come from
``SUPPORTED_PROVIDERS``: ``swap_hosts``, where the value may be sent, and
``content_hosts``, where what was stored with it is served back.  The proxy
opens both and scrubs responses from both; a credential it gets for either
names only the ``swap_hosts`` as the hosts it may be sent to, so the proxy's
own host check refuses to swap it into a request to a content host.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from pydantic import BaseModel

from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot.integration_creds import (
    ProviderTokenUnavailable,
    expert_allowed_ids,
    get_provider_token,
    given_to_box,
    granted_to_box,
)
from backend.copilot.providers import SUPPORTED_PROVIDERS, ProviderEntry
from backend.data.last_saved_tokens import last_saved_tokens
from backend.integrations.credential_scope import acting_only_as, credential_scope
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.expert_connections import (
    chat_actor,
    granted_now,
    one_look,
    team_expert_actor,
)
from backend.util.cache import cached
from backend.util.e2b_network import credential_record
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag.posthog import get_flag_client

logger = logging.getLogger(__name__)

# How long an answer about these chats is kept, and how long it may take.
_CHATS_ON_CACHE_SECONDS = 30
_CHATS_ON_TIMEOUT_SECONDS = 5
# The first question builds the flag client. On a thread of its own, so one that
# hangs holds up neither the event loop nor the threads everybody's swaps use.
_flag_client_builder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flags")


class SwapCredential(BaseModel):
    """One credential as the proxy swaps it: entry name to value, and the
    only hosts it may be sent to.

    *scrub_only* are values it never swaps in, only removes from what a host
    sends back.  *incomplete*: there may be more of those that can't be read
    now, so the proxy refuses what it would otherwise have scrubbed."""

    name: str
    values: dict[str, str]
    allowed_hosts: list[str]
    scrub_only: dict[str, str] = {}
    incomplete: bool = False


def _host_is_bound(host: str, allowed_hosts: list[str]) -> bool:
    """The same rule as ``host_in_list`` in ``swap_proxy/swap_proxy/swap.py``.

    Written twice because the two packages cannot import each other (their
    dependencies conflict), and the two must never disagree: that is what
    "enforced on both sides" rests on.  ``swap_credentials_test.py`` and the
    proxy's ``swap_test.py`` hold both to one table of hosts.
    """
    h = host.lower().split(":")[0]
    return any(
        h == entry or (entry.startswith(".") and h.endswith(entry))
        for entry in (e.lower() for e in allowed_hosts)
    )


def _bound_hosts(entry: ProviderEntry) -> list[str]:
    """Every host the proxy opens for a provider: where its value may go and
    where it may come back from.  A provider whose token is never swapped in
    still has its content hosts scrubbed."""
    return [*entry["swap_hosts"], *entry["content_hosts"]]


async def get_swap_bindings() -> dict[str, list[str]]:
    """Credential name to bound hosts, with no values: what lets the proxy
    leave every other host's traffic alone without asking."""
    return {
        slug: hosts
        for slug, entry in SUPPORTED_PROVIDERS.items()
        if (hosts := _bound_hosts(entry))
    }


class NoLiveBox(NotFoundError):
    """The box the proxy names is not a live box of the user's that gets swaps."""


async def _box_record(box: str, user_id: str) -> dict:
    """The egress record of the box asking, which must be a live box of
    *user_id*'s that gets swaps.  The proxy says which box a request comes
    from; this is the backend's own record of that box.

    Raises rather than answering ``None``: ``None`` reads as "not connected",
    and the proxy would pass that box's responses on unscrubbed.  An error is
    what makes it refuse them, which is right for a connection that outlived
    its box's credential (rotated at every reconnect), and for any mismatch
    between what the proxy and the backend know.
    """
    record = await credential_record(box)
    if (
        record is None
        or record.get("user_id") != user_id
        or record.get("swaps") is not True
    ):
        raise NoLiveBox("no live box of this user's that gets swaps")
    return record


@cached(maxsize=10_000, ttl_seconds=_CHATS_ON_CACHE_SECONDS)
async def _team_expert_chats_on(user_id: str) -> bool:
    """Whether chats with a team's expert are on for *user_id*. No when that can't
    be read in time."""
    try:
        async with asyncio.timeout(_CHATS_ON_TIMEOUT_SECONDS):
            await asyncio.get_running_loop().run_in_executor(
                _flag_client_builder, get_flag_client
            )
            return await team_expert_chats_enabled(user_id)
    except TimeoutError:
        # One that hangs keeps its thread, so the next ones wait for it too.
        logger.error(
            f"Whether team expert chats are on took over {_CHATS_ON_TIMEOUT_SECONDS} s "
            "to read; the credential swap refuses their computers until it answers"
        )
        return False
    except Exception:
        logger.warning("Could not read whether team expert chats are on", exc_info=True)
        return False


async def resolve_swap_credential(
    user_id: str, name: str, host: str, box: str
) -> Optional[SwapCredential]:
    """*user_id*'s credential called *name*, if it may be sent to *host*,
    for the box whose proxy credential is *box*.

    The values are the credentials of *name* granted to that box
    (``integration_creds.grant_to_box``), each under its id, which is what
    ``hsurr:<name>:<credential id>`` names.  A chat's box is granted the
    credential the chat would have been handed as a token (its pick, else the
    best match for the requested scopes); another of the user's accounts, or
    an id typed by hand, resolves to nothing.  An expert's box resolves only
    what its expert is granted.

    A provider outside the box's ceiling (``providers`` in its record, the
    run's ``CopilotPermissions``) comes back with no host it may be sent to:
    the proxy still scrubs the user's values out of what that provider's
    hosts send back, and swaps nothing.

    ``None`` for an unknown name, an unbound host, or a box that was given nothing
    of it: in each case the placeholder goes out as it is.  :class:`NoLiveBox` if
    *box* is not a live box of *user_id*'s that gets swaps (a revoked or rotated
    credential, a block's box), or if a team's expert works on it and such chats are
    switched off.  A failure to read the box's or the expert's grants raises too
    rather than answering ``None``: the proxy scrubs responses against this answer, so
    a failure has to reach it as an outage (it refuses what it cannot scrub), not as
    "nothing to scrub".

    What may go in and what is removed are two questions.  The grant answers the
    first.  The second is everything the box was given in the last 30 days it was
    used (``integration_creds.given_to_box``): one that yields no token (its refresh
    failed, it expired or was disconnected, it belongs to a team by now, the expert no
    longer has it) is not swapped in, and its token as last saved comes along in
    ``scrub_only`` (``last_saved_tokens``).  If those can't be asked for, the answer has
    the values that work and says it is ``incomplete``.  It says so too if a single one
    can't be read and no login works; beside one that works, that one is only logged.

    :class:`ProviderTokenUnavailable` when no login gives a token and either the last
    saved ones can't be asked for, or one that failed just now has none.
    """
    entry = SUPPORTED_PROVIDERS.get(name)
    if entry is None or not _host_is_bound(host, _bound_hosts(entry)):
        return None
    record = await _box_record(box, user_id)
    ceiling = record.get("providers")
    permitted = ceiling is None or name in ceiling
    sandbox_id = record.get("sandbox_id")
    granted = await granted_to_box(sandbox_id, name) if sandbox_id else set()
    # A grant is always something to remove, whether or not it reached the list.
    given = granted | (await given_to_box(sandbox_id, name) if sandbox_id else set())
    kind, _, owner_id = str(record.get("owner") or "").partition(":")
    values: dict[str, str] = {}
    scrub_only: dict[str, str] = {}
    failed: dict[str, ProviderTokenUnavailable] = {}
    # The organization whose connections the box was created with, from the
    # backend's own record of the box (``e2b_network._remember``), never from
    # the proxy: a grant resolves only within that organization's credentials.
    expert_id = owner_id if kind == "expert" else None
    if kind == "session":
        # A chat with a team's expert has a box of its own, which acts as it.
        # One made for a team's expert is asked about anew each time: a kept answer
        # would outlive its chat.
        made_for = record.get("teams_expert")
        actor = await chat_actor(
            user_id, owner_id, box=None if made_for else sandbox_id
        )
        expert_id = actor.expert_id if actor else None
        if made_for is not None and made_for != expert_id:
            # Its chat is gone, or another one has the id by now.
            raise NoLiveBox("the chat this box was made for is gone")
    else:
        actor = await team_expert_actor(user_id, expert_id)
    # Asked for a team's expert only: nobody else's swap waits for the answer.
    if actor is not None and not await _team_expert_chats_on(user_id):
        raise NoLiveBox("chats with a team's expert are switched off")
    organization_id = record.get("organization_id") or None
    with credential_scope(organization_id), acting_only_as(actor), one_look():
        allowed_ids = await expert_allowed_ids(user_id, expert_id)
        for credential_id in sorted(granted):
            # The token cache's path, keyed by the credential: one lookup per
            # granted credential, not one per stored account.  Locked:
            # concurrent resolves for two hosts must not both spend a
            # single-use refresh token, and this service runs on one event loop.
            try:
                token = await get_provider_token(
                    user_id,
                    name,
                    credential_id=credential_id,
                    allowed_ids=allowed_ids,
                    strict=True,
                    lock=True,
                )
            except ProviderTokenUnavailable as exc:
                failed[credential_id] = exc
                continue
            if token:
                values[credential_id] = token
    if actor is not None and values:
        # The first may have gone while a later one waited for its refresh.
        still = await granted_now(actor)
        for id in list(values):
            if id not in still and not is_system_credential(id):
                scrub_only[id] = values.pop(id)
    incomplete = False
    if without := given - values.keys() - scrub_only.keys():
        try:
            saved = await last_saved_tokens(user_id, organization_id, name, without)
            scrub_only |= {id: token for id, token in saved.items() if token}
            # One unreadable row doesn't stop a login that works. Without one, there
            # is nothing to keep working.
            incomplete = not values and None in saved.values()
        except Exception as exc:
            logger.warning(
                f"Could not read the saved {name} tokens that answers to a box of user "
                f"{user_id} are cleaned of, so they are refused: {type(exc).__name__}"
            )
            if not values:
                raise ProviderTokenUnavailable(name) from exc
            incomplete = True
    if unknown := failed.keys() - scrub_only.keys():
        # It was there a moment ago, and nobody can say what it was.
        if not values:
            raise failed[min(unknown)]
        incomplete = True
    if not (values or scrub_only or incomplete):
        return None
    return SwapCredential(
        name=name,
        values=values,
        allowed_hosts=list(entry["swap_hosts"]) if permitted else [],
        scrub_only=scrub_only,
        incomplete=incomplete,
    )
