"""Auto-credential resolution for picker-style block inputs (e.g. Google Drive).

Shared between the graph executor (``backend/executor/manager.py``) and the
CoPilot direct-block-execution path (``backend/copilot/tools/helpers.py``)
so both handle ``_credentials_id`` payloads identically.
"""

import logging
from typing import Any

from backend.blocks._base import BlockSchema
from backend.data.db_accessors import experts_db
from backend.executor.run_credentials import read_run_credentials
from backend.integrations.credential_lease import CredentialLease
from backend.integrations.credential_scope import usable_here
from backend.integrations.credentials_store import (
    is_system_credential,
    provider_matches,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager

logger = logging.getLogger(__name__)


class MissingAutoCredentialsError(ValueError):
    """Raised when a picker-style field lacks a usable ``_credentials_id``.

    Distinct from generic ``ValueError`` so callers (e.g. the CoPilot
    run_capability path) can branch on "needs picker interaction" and return a
    structured response instead of a bare error.
    """


def picked_credential_ids(
    input_model: type[BlockSchema], input_data: dict[str, Any]
) -> dict[str, str]:
    """The credential each picker kwarg runs with, as ``acquire_auto_credentials``
    leases it. A file chained in or not picked yet names none."""
    picked: dict[str, str] = {}
    for kwarg_name, info in input_model.get_auto_credentials_fields().items():
        file = input_data.get(info["field_name"])
        if isinstance(file, dict) and (cred_id := _usable_login(file)):
            picked[kwarg_name] = cred_id
    return picked


def _usable_login(file: dict[str, Any]) -> str | None:
    """The one check for a login that gets leased: if callers disagreed, a chat
    would lease it twice and wait on its own lock."""
    cred_id = file.get("_credentials_id")
    return cred_id if isinstance(cred_id, str) and cred_id.strip() else None


async def acquire_auto_credentials(
    input_model: type[BlockSchema],
    input_data: dict[str, Any],
    creds_manager: IntegrationCredentialsManager,
    user_id: str,
    expert_id: str | None = None,
    organization_id: str | None = None,
) -> tuple[dict[str, Any], list[CredentialLease]]:
    """Resolve ``auto_credentials`` from ``GoogleDriveFileField``-style inputs.

    ``expert_id`` holds the picker credentials to that expert's grants, the same
    allow-list the explicit credential fields go through. With the run's
    ``organization_id``, a picked sign-in that isn't the user's own resolves
    to a team's or the organization's when they may use it
    (`read_run_credentials`).

    Returns:
        (extra_exec_kwargs, locks): kwargs to inject into block execution,
        and credential locks to release after execution completes.

    Raises:
        MissingAutoCredentialsError: when a field is missing or lacks a
            ``_credentials_id``. Caller can decide whether to surface a
            picker UI or fail outright.
        ValueError: for other validation failures (invalid cred id, etc.).
    """
    extra_exec_kwargs: dict[str, Any] = {}
    leases: list[CredentialLease] = []
    allowed: set[str] | None = None

    try:
        for kwarg_name, info in input_model.get_auto_credentials_fields().items():
            field_name = info["field_name"]
            provider = info.get("config", {}).get("provider", "external service")
            field_data = input_data.get(field_name)

            if field_data and isinstance(field_data, dict):
                if "_credentials_id" in field_data:
                    cred_id = field_data["_credentials_id"]
                    if cred_id is None:
                        # Explicitly None means the value is being chained in
                        # at execution time from an upstream block — skip.
                        continue
                    if not _usable_login(field_data):
                        file_name = field_data.get("name", "selected file")
                        raise ValueError(
                            f"{provider.capitalize()} credential id for "
                            f"'{file_name}' in field '{field_name}' is empty "
                            f"or invalid. Please open the workflow in the "
                            f"builder and re-select the file."
                        )
                    file_name = field_data.get("name", "selected file")
                    if expert_id is not None and not is_system_credential(cred_id):
                        if allowed is None:
                            allowed = usable_here(
                                await experts_db().expert_allowed_credential_ids(
                                    user_id, expert_id
                                )
                            )
                        if cred_id not in allowed:
                            raise ValueError(
                                f"{provider.capitalize()} credentials for "
                                f"'{file_name}' in field '{field_name}' have "
                                f"not been granted to this expert. Grant them "
                                f"on the expert's Integrations page."
                            )
                    try:
                        lease, _ = await read_run_credentials(
                            lambda manager, key: manager.acquire_lease(key, cred_id),
                            creds_manager,
                            user_id=user_id,
                            organization_id=organization_id,
                            credentials_id=cred_id,
                        )
                    except ValueError:
                        raise ValueError(
                            f"{provider.capitalize()} credentials for "
                            f"'{file_name}' in field '{field_name}' are not "
                            f"available in your account. "
                            f"This can happen if the workflow was created by "
                            f"another user or the credentials were deleted. "
                            f"Please open the workflow in the builder and "
                            f"re-select the file to authenticate with your "
                            f"own account."
                        )
                    leases.append(lease)
                    credentials = lease.credentials
                    if provider != "external service" and not provider_matches(
                        credentials.provider, provider
                    ):
                        raise ValueError(
                            f"Credentials for field '{field_name}' use provider "
                            f"'{credentials.provider}', expected '{provider}'"
                        )
                    expected_type = info.get("config", {}).get("type")
                    if expected_type and credentials.type != expected_type:
                        raise ValueError(
                            f"Credentials for field '{field_name}' use type "
                            f"'{credentials.type}', expected '{expected_type}'"
                        )
                    extra_exec_kwargs[kwarg_name] = credentials
                else:
                    file_name = field_data.get("name", "selected file")
                    raise MissingAutoCredentialsError(
                        f"Authentication missing for '{file_name}' in field "
                        f"'{field_name}'. The CoPilot chat will render the "
                        f"{provider.capitalize()} picker inline — pick the "
                        f"file there; re-invoking `run_capability` with a bare "
                        f"id/URL will not authenticate."
                    )
            elif field_data is None and field_name not in input_data:
                # Field not in input_data at all = connected from upstream, skip
                pass
            elif field_data is None or field_data == "":
                raise MissingAutoCredentialsError(
                    f"No file selected for '{field_name}'. The CoPilot chat "
                    f"will render the {provider.capitalize()} picker inline "
                    f"— pick the file there; `run_capability` will re-run "
                    f"automatically with the populated value."
                )
            else:
                raise ValueError(
                    f"Invalid {type(field_data).__name__} value for "
                    f"'{field_name}': this field expects a picker-populated "
                    f"object carrying the user's credentials, not a bare "
                    f"value. Please re-select the file via the picker to "
                    f"provide {provider.capitalize()} authentication."
                )
    except BaseException:
        # Release any locks already acquired so failures on later fields
        # don't strand earlier credentials until Redis TTL expires them.
        for lease in leases:
            try:
                await lease.release()
            except Exception as release_exc:
                logger.warning(
                    "Failed to release auto-credential lock after "
                    "acquisition error: %s",
                    release_exc,
                )
        raise

    return extra_exec_kwargs, leases
