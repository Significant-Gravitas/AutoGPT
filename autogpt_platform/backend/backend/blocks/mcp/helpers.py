"""Shared MCP helpers used by blocks, copilot tools, and API routes."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlparse

from backend.data.model import OAuth2Credentials
from backend.integrations.credential_lease import CredentialLease
from backend.integrations.credential_scope import acting_team_expert
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import turn_connections
from backend.integrations.providers import ProviderName

logger = logging.getLogger(__name__)


def normalize_mcp_url(url: str) -> str:
    """Normalize an MCP server URL for consistent credential matching.

    Strips leading/trailing whitespace and a single trailing slash so that
    ``https://mcp.example.com/`` and ``https://mcp.example.com`` resolve to
    the same stored credential.

    A URL with no scheme gets ``https://``. That is the user omitting a scheme
    rather than asking for cleartext — but the reason it belongs *here* is
    matching, not politeness: the credential is stored under this value and
    every lookup re-derives it from user input through this same function, so
    the default has to be applied in one place or storage and lookup disagree.
    """
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = f"https://{url}"
    return url


def server_host(server_url: str) -> str:
    """Extract the hostname from a server URL for display purposes.

    Uses ``parsed.hostname`` (never ``netloc``) to strip any embedded
    username/password before surfacing the value in UI messages.
    """
    try:
        parsed = urlparse(server_url)
        return parsed.hostname or server_url
    except Exception:
        return server_url


def is_manual_mcp_credential(credentials: OAuth2Credentials) -> bool:
    """Whether an MCP credential was pasted by the user rather than obtained via OAuth.

    Manual credentials are ``OAuth2Credentials`` rows with no refresh token and
    no OAuth client metadata, so they must not be refreshed or rewritten as if
    they were OAuth grants.
    """
    metadata = credentials.metadata or {}
    return (
        credentials.refresh_token is None
        and not metadata.get("mcp_token_url")
        and not metadata.get("mcp_client_id")
    )


def mcp_authorization_header(credentials: OAuth2Credentials) -> str:
    """Build the Authorization value for a *stored* MCP credential.

    Reads the scheme from metadata and never re-parses the secret.  Rows with
    ``mcp_auth_scheme`` hold a canonical ``"<Scheme> <credential>"``; older
    rows hold a bare token that was always sent as Bearer.
    """
    token = credentials.access_token.get_secret_value()
    if (credentials.metadata or {}).get("mcp_auth_scheme"):
        return token
    return f"Bearer {token}"


def parse_mcp_content(
    content: list[dict[str, Any]],
    structured_content: Any = None,
) -> Any:
    """Parse MCP tool response content into a plain Python value.

    - text items: parsed as JSON when possible, kept as str otherwise
    - image items: kept as ``{type, data, mimeType}`` dict for frontend rendering
    - resource items: unwrapped to their resource payload dict

    ``structured_content`` (any JSON value, even an empty one) stands in for
    the text when a tool sends structured content and no text, beside any
    image and resource items.  Text wins when both are sent: FastMCP sends a
    ``-> int`` tool's ``3`` as the text ``"3"`` with ``{"result": 3}`` as
    structured content.

    Single-item responses are unwrapped from the list; multiple items are
    returned as a list; empty content returns ``None``.
    """
    use_structured = structured_content is not None and not any(
        item.get("type") == "text" and item.get("text") for item in content
    )
    output_parts: list[Any] = [structured_content] if use_structured else []
    for item in content:
        item_type = item.get("type")
        if item_type == "text" and not use_structured:
            text = item.get("text", "")
            try:
                output_parts.append(json.loads(text))
            except (json.JSONDecodeError, ValueError):
                output_parts.append(text)
        elif item_type == "image":
            output_parts.append(
                {
                    "type": "image",
                    "data": item.get("data"),
                    "mimeType": item.get("mimeType"),
                }
            )
        elif item_type == "resource":
            output_parts.append(item.get("resource", {}))

    if len(output_parts) == 1:
        return output_parts[0]
    return output_parts or None


async def invalidate_mcp_credential(user_id: str, credential_id: str) -> None:
    """Delete a stored MCP credential that the server just rejected.

    Called from the copilot's ``run_mcp_tool`` path when an MCP server
    returns 401/403 with a credential we *do* have on file — meaning the
    token was revoked or expired server-side without our local
    ``access_token_expires_at`` knowing.  Removing the dead row prevents
    ``auto_lookup_mcp_credential`` from feeding the same stale token back
    on the next attempt and lets the user re-auth cleanly via the setup
    card.  Failures are swallowed (best-effort) — the worst case is a
    second loop through the same code path, which still surfaces the
    setup card.
    """
    if acting_team_expert() is not None:
        # The team's: one chat's refusal doesn't take it from everybody.
        logger.info("Kept rejected MCP credential %s of a team's", credential_id)
        return
    try:
        mgr = IntegrationCredentialsManager()
        # Go through ``mgr.delete`` (not ``store.delete_creds_by_id``) so the
        # per-credential lock + ``_invoke_creds_changed_hook`` fire — the hook
        # evicts any cached provider token for the user.
        await mgr.delete(user_id, credential_id)
        logger.info("Invalidated stale MCP credential %s", credential_id)
    except ValueError:
        # ``mgr.delete`` raises ``ValueError`` when the credential is
        # already gone (e.g. the user deleted it manually in Settings
        # between the ``auto_lookup_mcp_credential`` call and now).  Not
        # a problem — the goal was "this row should not exist" and it
        # doesn't.  Demote to debug so we don't spam warnings on retries.
        logger.debug("MCP credential %s already gone during invalidate", credential_id)
    except Exception:
        logger.warning(
            "Failed to invalidate stale MCP credential %s",
            credential_id,
            exc_info=True,
        )


async def auto_lookup_mcp_credential(
    user_id: str,
    server_url: str,
    lease_sink: list[CredentialLease] | None = None,
    allowed_ids: set[str] | None = None,
) -> OAuth2Credentials | None:
    """Look up the best stored MCP credential for *server_url*.

    The caller should pass a **normalized** URL (via :func:`normalize_mcp_url`)
    so the comparison with ``mcp_server_url`` in credential metadata matches.

    Acquires and returns the matching credential under a live lease. The caller
    must keep the lease in ``lease_sink`` for the full provider action, race the
    action against lease failure, and release the lease afterward.
    ``allowed_ids`` narrows the candidates before ranking, so an expert whose
    grant is outranked by an ungranted row still gets the one it may use.

    Returns the credential with the latest ``access_token_expires_at``, refreshed
    if it can expire and needs it, or ``None`` when no match is found.

    A failed refresh also yields ``None``, deliberately. Returning the stale
    access token instead would earn a 401 from the server, and the caller
    treats a 401 on a credential it *has* as proof the token is dead — so a
    transient outage at the provider's token endpoint would delete a row whose
    refresh token is still perfectly good.
    """
    try:
        mgr = turn_connections(IntegrationCredentialsManager())
        mcp_creds = await mgr.store.get_creds_by_provider(
            user_id, ProviderName.MCP.value
        )

        # Best match: a manually pasted credential outranks an OAuth row, then
        # the latest expiry, then the last row in iteration order.
        def rank(cred: OAuth2Credentials) -> tuple[int, float]:
            return (
                1 if is_manual_mcp_credential(cred) else 0,
                cred.access_token_expires_at or 0,
            )

        best: OAuth2Credentials | None = None
        for cred in mcp_creds:
            if (
                isinstance(cred, OAuth2Credentials)
                and (cred.metadata or {}).get("mcp_server_url") == server_url
                and (allowed_ids is None or cred.id in allowed_ids)
            ):
                if best is None or rank(cred) >= rank(best):
                    best = cred
        if lease_sink is None:
            # Manual credentials have no token endpoint to refresh against.
            if best and not is_manual_mcp_credential(best):
                best = await mgr.refresh_if_needed(user_id, best)
            if best:
                logger.info(
                    "Auto-resolved MCP credential %s for %s", best.id, server_url
                )
            return best
        if not best:
            return None

        lease = await mgr.acquire_lease(user_id, best.id)
        credentials = lease.credentials
        if not (
            isinstance(credentials, OAuth2Credentials)
            and credentials.provider == ProviderName.MCP.value
            and (credentials.metadata or {}).get("mcp_server_url") == server_url
        ):
            await lease.release()
            return None
        lease_sink.append(lease)
        logger.info(
            "Auto-resolved leased MCP credential %s for %s",
            credentials.id,
            server_url,
        )
        return credentials
    except Exception:
        logger.warning("Auto-lookup MCP credential failed", exc_info=True)
        return None


async def release_mcp_credential_leases(
    leases: list[CredentialLease],
) -> None:
    while leases:
        lease = leases.pop()
        try:
            await lease.release()
        except Exception:
            logger.warning("Failed to release MCP credential lease", exc_info=True)
