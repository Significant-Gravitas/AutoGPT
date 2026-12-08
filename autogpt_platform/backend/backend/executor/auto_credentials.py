"""Auto-credential resolution for picker-style block inputs (e.g. Google Drive).

Shared between the graph executor (``backend/executor/manager.py``) and the
CoPilot direct-block-execution path (``backend/copilot/tools/helpers.py``)
so both handle ``_credentials_id`` payloads identically.
"""

import copy
import logging
from typing import Any, Mapping

from backend.blocks._base import BlockSchema
from backend.data.db_accessors import experts_db
from backend.executor.run_credentials import read_run_credentials
from backend.integrations.credential_lease import CredentialLease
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


async def acquire_auto_credentials(
    input_model: type[BlockSchema],
    input_data: dict[str, Any],
    creds_manager: IntegrationCredentialsManager,
    user_id: str,
    credentials_owner_id: str | None = None,
    owner_field_values: Mapping[str, Mapping[str, Any]] | None = None,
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

    Args:
        credentials_owner_id: Graph owner for an OWNER-mode grant run.
        owner_field_values: Field-bound picker values from the graph's baked
            ``input_default``. OWNER mode replaces the entire matching picker
            value with this trusted copy, so a consumer cannot pair an owner's
            credential id with another field or arbitrary resource id.

    Raises:
        MissingAutoCredentialsError: when a field is missing or lacks a
            ``_credentials_id``. Caller can decide whether to surface a
            picker UI or fail outright.
        ValueError: for other validation failures (invalid cred id, etc.).
    """
    extra_exec_kwargs: dict[str, Any] = {}
    leases: list[CredentialLease] = []
    owner_field_values = owner_field_values or {}
    allowed: set[str] | None = None

    try:
        for kwarg_name, info in input_model.get_auto_credentials_fields().items():
            field_name = info["field_name"]
            provider = info.get("config", {}).get("provider", "external service")
            owner_field_data = owner_field_values.get(field_name)
            uses_owner = (
                credentials_owner_id is not None and owner_field_data is not None
            )
            field_data = (
                copy.deepcopy(owner_field_data)
                if uses_owner
                else input_data.get(field_name)
            )
            if uses_owner:
                input_data[field_name] = field_data

            if field_data and isinstance(field_data, dict):
                if "_credentials_id" in field_data:
                    cred_id = field_data["_credentials_id"]
                    if cred_id is None:
                        # Explicitly None means the value is being chained in
                        # at execution time from an upstream block — skip.
                        continue
                    if not isinstance(cred_id, str) or not cred_id.strip():
                        file_name = field_data.get("name", "selected file")
                        raise ValueError(
                            f"{provider.capitalize()} credential id for "
                            f"'{file_name}' in field '{field_name}' is empty "
                            f"or invalid. Please open the workflow in the "
                            f"builder and re-select the file."
                        )
                    file_name = field_data.get("name", "selected file")
                    resolve_user_id = (
                        credentials_owner_id
                        if uses_owner and credentials_owner_id is not None
                        else user_id
                    )
                    if expert_id is not None and not is_system_credential(cred_id):
                        if allowed is None:
                            allowed = set(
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
                            resolve_user_id=resolve_user_id,
                            organization_id=organization_id,
                            credentials_id=cred_id,
                        )
                    except ValueError:
                        if resolve_user_id != user_id:
                            # OWNER mode: the graph owner's referenced file
                            # credential is gone. Fail loudly — never fall back
                            # to the consumer's store.
                            raise ValueError(
                                f"{provider.capitalize()} credentials for "
                                f"'{file_name}' in field '{field_name}' are "
                                f"shared to run on the graph owner's account, "
                                f"but the owner's credential is unavailable "
                                f"(missing, deleted, or revoked). The graph "
                                f"owner must re-select the file."
                            )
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
