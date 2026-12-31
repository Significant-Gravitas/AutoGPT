"""What an organization keeps in ``Organization.settings``, and the setting for who
may add and change the workflows in its own home, which belong to the whole
organization. ``backend.data.ownership`` asks that one."""

import json
from typing import Any, Literal

# Its owner and admins, or every member.
CompanyWorkflowManagers = Literal["ADMINS", "MEMBERS"]

_WORKFLOWS_KEY = "companyWorkflows"
_MANAGERS = "managers"


def settings_dict(settings: object) -> dict[str, Any]:
    """An Organization.settings value as a dict of the caller's own.

    The column can hold a parsed dict or the raw JSON-string form; anything
    unrecognized collapses to an empty dict so a read-modify-write never
    clobbers on malformed input (it just rebuilds from empty).
    """
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except json.JSONDecodeError:
            return {}
    return dict(settings) if isinstance(settings, dict) else {}


def company_workflow_managers(settings: object) -> CompanyWorkflowManagers:
    """Who *settings*, the organization's, let manage its workflows: its owner and
    admins unless they say every member, in the one way this writes it."""
    kept = settings_dict(settings).get(_WORKFLOWS_KEY)
    everyone = isinstance(kept, dict) and kept.get(_MANAGERS) == "MEMBERS"
    return "MEMBERS" if everyone else "ADMINS"


def with_company_workflow_managers(
    settings: dict[str, Any], managers: CompanyWorkflowManagers
) -> dict[str, Any]:
    """*settings* with *managers* set and everything else kept."""
    kept = settings.get(_WORKFLOWS_KEY)
    kept = kept if isinstance(kept, dict) else {}
    return {**settings, _WORKFLOWS_KEY: {**kept, _MANAGERS: managers}}
