"""Manage an expert's installed workflows and credential grants from chat.

An expert session installs onto itself. Personal AutoPilot names the expert.
Credential grants are the owner's decision, so grant/revoke live in the
``expert_admin`` group and run only in an Otto chat the owner is typing in.
"""

import logging
from datetime import datetime, timezone
from typing import Any

from backend.api.features.experts.models import (
    ExpertCredentialRef,
    ExpertWorkflowRef,
    InstalledExpertWorkflow,
)
from backend.copilot.context import is_unattended_turn
from backend.copilot.limit_report import cut_to_limit, report_limit_hit
from backend.copilot.model import ChatSession, PendingQuestion
from backend.data.activity_event import ActivityEventDraft
from backend.data.db_accessors import chat_db, experts_db
from backend.util.exceptions import ConflictError, ExpertNotFoundError, NotFoundError

from .base import BaseTool
from .expert_proposal import autopilot_session_guard
from .expert_scope import resolve_target_expert, settle_expert_grants
from .models import ErrorResponse, ResponseType, ToolResponseBase
from .utils import fetch_graph_from_store_slug

logger = logging.getLogger(__name__)

_EXPERT_ID_PARAM = {
    "type": "string",
    "description": "Target expert (AutoPilot only; experts act on themselves).",
    "entity": "expert",
}


class ExpertWorkflowResponse(ToolResponseBase):
    type: ResponseType = ResponseType.EXPERT_WORKFLOW
    expert_id: str
    workflow_id: str | None = None
    library_agent_id: str | None = None
    graph_id: str | None = None
    name: str | None = None


class ExpertCredentialsResponse(ToolResponseBase):
    type: ResponseType = ResponseType.EXPERT_CREDENTIALS
    expert_id: str
    granted: list[ExpertCredentialRef]


class InstallExpertWorkflowTool(BaseTool):
    @property
    def name(self) -> str:
        return "install_expert_workflow"

    @property
    def description(self) -> str:
        return (
            "Install a workflow on an expert so it can run it. Give exactly one "
            "source: library_agent_id, username_agent_slug, or "
            "store_listing_version_id."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "library_agent_id": {
                    "type": "string",
                    "description": "Library agent.",
                    "entity": "library_agent",
                },
                "username_agent_slug": {
                    "type": "string",
                    "description": "Marketplace 'creator/slug'.",
                    "title": "Marketplace workflow",
                },
                "store_listing_version_id": {
                    "type": "string",
                    "description": "Marketplace listing version.",
                    "title": "Marketplace workflow",
                    "entity": "store_listing",
                },
                "expert_id": _EXPERT_ID_PARAM,
            },
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        library_agent_id: str = "",
        username_agent_slug: str = "",
        store_listing_version_id: str = "",
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        target = await resolve_target_expert(user_id, session, expert_id)
        if isinstance(target, ErrorResponse):
            return target
        sources = [
            s
            for s in (library_agent_id, username_agent_slug, store_listing_version_id)
            if s.strip()
        ]
        if len(sources) != 1:
            return ErrorResponse(
                message=(
                    "Provide exactly one of library_agent_id, "
                    "username_agent_slug, or store_listing_version_id."
                ),
                session_id=session_id,
            )
        try:
            listing_id = store_listing_version_id.strip() or None
            if username_agent_slug.strip():
                listing_id = await _listing_id_from_slug(username_agent_slug)
                if listing_id is None:
                    return ErrorResponse(
                        message=f"Marketplace workflow '{username_agent_slug}' not found",
                        session_id=session_id,
                    )
            await settle_expert_grants(user_id, session, target)
            ref: InstalledExpertWorkflow = await experts_db().install_workflow(
                user_id,
                target,
                library_agent_id=library_agent_id.strip() or None,
                store_listing_version_id=listing_id,
            )
        except ExpertNotFoundError:
            return ErrorResponse(
                message="This expert is no longer available.",
                error="expert_not_found",
                session_id=session_id,
            )
        except (NotFoundError, ConflictError, ValueError) as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        name = ref.name or "workflow"
        if ref.already_there is None:
            done = f"Installed '{name}' on expert {target}."
        elif ref.already_there == "this_version":
            done = f"Expert {target} had '{name}' already, so nothing was installed."
        elif ref.already_there == "older_version":
            done = (
                f"Expert {target} has '{name}' already, in an older version, so nothing "
                "was installed. Before you run it, offer the user the newer one: "
                "updating the workflow in the library moves the expert to it."
            )
        else:
            done = (
                f"Expert {target} has '{name}' already, in a newer version, so nothing "
                "was installed."
            )
        return ExpertWorkflowResponse(
            expert_id=target,
            workflow_id=ref.id,
            library_agent_id=ref.library_agent_id,
            graph_id=ref.graph_id,
            name=ref.name,
            message=(
                f"{done} Run {'it' if ref.already_there != 'older_version' else 'the one it has'} "
                f"with run_agent using library_agent_id='{ref.library_agent_id}'."
            ),
            session_id=session_id,
        )


async def _listing_id_from_slug(slug: str) -> str | None:
    if "/" not in slug:
        return None
    username, agent_name = slug.strip().split("/", 1)
    _, details = await fetch_graph_from_store_slug(username, agent_name)
    return details.store_listing_version_id if details is not None else None


class RemoveExpertWorkflowTool(BaseTool):
    @property
    def name(self) -> str:
        return "remove_expert_workflow"

    @property
    def description(self) -> str:
        return "Uninstall a workflow from an expert (agent stays in the library)."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "workflow_id": {
                    "type": "string",
                    "description": "Installed workflow.",
                    "entity": "expert_workflow",
                },
                "library_agent_id": {
                    "type": "string",
                    "description": "Library agent.",
                    "entity": "library_agent",
                },
                "expert_id": _EXPERT_ID_PARAM,
            },
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        workflow_id: str = "",
        library_agent_id: str = "",
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        target = await resolve_target_expert(user_id, session, expert_id)
        if isinstance(target, ErrorResponse):
            return target
        expert = await experts_db().get_expert(user_id, target)
        if expert is None:
            return ErrorResponse(
                message="This expert is no longer available.",
                error="expert_not_found",
                session_id=session_id,
            )
        selectors = [v.strip() for v in (workflow_id, library_agent_id) if v.strip()]
        if len(selectors) != 1:
            return ErrorResponse(
                message="Provide exactly one of workflow_id or library_agent_id.",
                session_id=session_id,
            )
        row = next(
            (
                w
                for w in expert.workflows
                if w.id == workflow_id.strip()
                or (
                    library_agent_id.strip()
                    and w.library_agent_id == library_agent_id.strip()
                )
            ),
            None,
        )
        if row is None:
            return ErrorResponse(
                message="That workflow is not installed on this expert.",
                error="workflow_not_installed",
                session_id=session_id,
            )
        try:
            stopped = await experts_db().remove_workflow(user_id, target, row.id)
        except (ExpertNotFoundError, NotFoundError) as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        message = f"Removed '{row.name or 'workflow'}' from expert {target}."
        if stopped:
            message += " Also stopped: " + ", ".join(stopped) + "."
        return ExpertWorkflowResponse(
            expert_id=target,
            workflow_id=row.id,
            library_agent_id=row.library_agent_id,
            graph_id=row.graph_id,
            name=row.name,
            message=message,
            session_id=session_id,
        )


class GrantExpertCredentialTool(BaseTool):
    @property
    def name(self) -> str:
        return "grant_expert_credential"

    @property
    def description(self) -> str:
        return "Let an expert use one of the owner's credentials (id from a missing-credentials hint)."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expert_id": {
                    "type": "string",
                    "description": "Expert to grant to.",
                    "entity": "expert",
                },
                "credential_id": {
                    "type": "string",
                    "description": "Credential id.",
                    "entity": "credential",
                },
            },
            "required": ["expert_id", "credential_id"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        expert_id: str = "",
        credential_id: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        # An expert session falls through to _change_grant's refusal, which
        # names the tool it may use instead.
        if session.expert_id is None and (
            error := autopilot_session_guard(user_id, session)
        ):
            return error
        return await _change_grant(
            user_id, session, expert_id, credential_id, grant=True
        )


class RevokeExpertCredentialTool(BaseTool):
    @property
    def name(self) -> str:
        return "revoke_expert_credential"

    @property
    def description(self) -> str:
        return "Stop an expert from using one of the owner's integration credentials."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expert_id": {
                    "type": "string",
                    "description": "Expert to revoke from.",
                    "entity": "expert",
                },
                "credential_id": {
                    "type": "string",
                    "description": "Credential id.",
                    "entity": "credential",
                },
            },
            "required": ["expert_id", "credential_id"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        expert_id: str = "",
        credential_id: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        # An expert session falls through to _change_grant's refusal, which
        # names the tool it may use instead.
        if session.expert_id is None and (
            error := autopilot_session_guard(user_id, session)
        ):
            return error
        return await _change_grant(
            user_id, session, expert_id, credential_id, grant=False
        )


async def _change_grant(
    user_id: str | None,
    session: ChatSession,
    expert_id: str,
    credential_id: str,
    *,
    grant: bool,
) -> ToolResponseBase:
    session_id = session.session_id
    if not user_id:
        return ErrorResponse(message="Authentication required", session_id=session_id)
    if session.expert_id is not None:
        return ErrorResponse(
            message=(
                "An expert cannot change credential grants. Use "
                "tool:request_credential_grant to ask the user for access."
            ),
            error="access_denied",
            session_id=session_id,
        )
    if is_unattended_turn():
        return ErrorResponse(
            message=(
                "The user did not start this turn, so it cannot change an "
                "expert's credentials. Tell them what the expert needs; they "
                "change its access from the expert's Integrations page."
            ),
            error="access_denied",
            session_id=session_id,
        )
    target = await resolve_target_expert(user_id, session, expert_id.strip() or None)
    if isinstance(target, ErrorResponse):
        return target
    if not credential_id.strip():
        return ErrorResponse(message="credential_id is required", session_id=session_id)
    try:
        if grant:
            granted = await experts_db().grant_expert_credentials(
                user_id, target, [credential_id.strip()]
            )
        else:
            granted = await experts_db().revoke_expert_credential(
                user_id, target, credential_id.strip()
            )
    except ExpertNotFoundError:
        return ErrorResponse(
            message="This expert is no longer available.",
            error="expert_not_found",
            session_id=session_id,
        )
    except ValueError as exc:
        return ErrorResponse(message=str(exc), session_id=session_id)
    verb = "Granted" if grant else "Revoked"
    return ExpertCredentialsResponse(
        expert_id=target,
        granted=granted,
        message=(
            f"{verb} credential {credential_id} for expert {target}. "
            f"It now has {len(granted)} granted credential(s)."
        ),
        session_id=session_id,
    )


class ExpertWorkflowsResponse(ToolResponseBase):
    type: ResponseType = ResponseType.EXPERT_WORKFLOWS
    expert_id: str
    workflows: list[ExpertWorkflowRef]


class ListExpertWorkflowsTool(BaseTool):
    @property
    def name(self) -> str:
        return "list_expert_workflows"

    @property
    def description(self) -> str:
        return "List an expert's installed workflows (the only ones it can run)."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"expert_id": _EXPERT_ID_PARAM},
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        target = await resolve_target_expert(user_id, session, expert_id)
        if isinstance(target, ErrorResponse):
            return target
        expert = await experts_db().get_expert(user_id, target)
        if expert is None:
            return ErrorResponse(
                message="This expert is no longer available.",
                error="expert_not_found",
                session_id=session_id,
            )
        lines = "; ".join(
            f"{w.name or 'Unnamed'} (workflow_id={w.id}, "
            f"library_agent_id={w.library_agent_id})"
            for w in expert.workflows
        )
        return ExpertWorkflowsResponse(
            expert_id=target,
            workflows=expert.workflows,
            message=(
                f"{len(expert.workflows)} workflow(s) installed on {expert.name}: "
                f"{lines or 'none'}. Add more with tool:install_expert_workflow."
            ),
            session_id=session_id,
        )


class ListExpertCredentialsTool(BaseTool):
    @property
    def name(self) -> str:
        return "list_expert_credentials"

    @property
    def description(self) -> str:
        return "List the credentials an expert has been granted."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"expert_id": _EXPERT_ID_PARAM},
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        target = await resolve_target_expert(user_id, session, expert_id)
        if isinstance(target, ErrorResponse):
            return target
        try:
            granted = await experts_db().list_expert_credentials(user_id, target)
        except ExpertNotFoundError:
            return ErrorResponse(
                message="This expert is no longer available.",
                error="expert_not_found",
                session_id=session_id,
            )
        lines = "; ".join(
            f"{c.title} ({c.provider}, credential_id={c.credential_id})"
            for c in granted
        )
        return ExpertCredentialsResponse(
            expert_id=target,
            granted=granted,
            message=(
                f"Expert {target} can use {len(granted)} credential(s): "
                f"{lines or 'none'}. Platform system credentials are always available."
            ),
            session_id=session_id,
        )


class CredentialGrantRequestedResponse(ToolResponseBase):
    type: ResponseType = ResponseType.CREDENTIAL_GRANT_REQUESTED
    expert_id: str
    credential_id: str
    provider: str | None = None


# A credential id is a UUID, so a longer one is refused rather than cut: the
# grant it asks for is looked up by exactly this id.
MAX_CREDENTIAL_ID_LENGTH = 128
MAX_PROVIDER_SLUG_LENGTH = 64


class RequestCredentialGrantTool(BaseTool):
    """An expert asks the owner for one of the account's credentials.

    The request is recorded as this chat's pending question, so it appears
    on Home under "Needs you", and as an integration activity event. Only the
    owner can grant it — on the expert's Integrations page or from personal
    AutoPilot with grant_expert_credential.
    """

    @property
    def name(self) -> str:
        return "request_credential_grant"

    @property
    def description(self) -> str:
        return (
            "Ask the owner to grant this expert an account credential, then "
            "stop and wait for their answer."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "credential_id": {
                    "type": "string",
                    "description": "Credential id.",
                    "maxLength": MAX_CREDENTIAL_ID_LENGTH,
                },
                "provider": {
                    "type": "string",
                    "description": "Provider slug, for the note.",
                    "maxLength": MAX_PROVIDER_SLUG_LENGTH,
                },
                "reason": {
                    "type": "string",
                    "description": "What it unblocks, one sentence.",
                    "maxLength": 300,
                },
            },
            "required": ["credential_id"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    def activity_event(
        self, session: ChatSession, result: ToolResponseBase, **kwargs
    ) -> ActivityEventDraft | None:
        if not isinstance(result, CredentialGrantRequestedResponse):
            return None
        return ActivityEventDraft(
            category="INTEGRATION",
            event_type="credential.grant_requested",
            title=f"Expert asked for access to a {result.provider or 'credential'}",
            expert_id=result.expert_id,
            session_id=session.session_id,
            provider=result.provider,
            object_id=result.credential_id,
        )

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        credential_id: str = "",
        provider: str = "",
        reason: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        if session.expert_id is None:
            return ErrorResponse(
                message=(
                    "Personal AutoPilot already holds every credential; use "
                    "tool:grant_expert_credential to give one to an expert."
                ),
                error="not_an_expert_session",
                session_id=session_id,
            )
        credential_id = credential_id.strip()
        if not credential_id:
            return ErrorResponse(
                message="credential_id is required", session_id=session_id
            )
        if len(credential_id) > MAX_CREDENTIAL_ID_LENGTH:
            report_limit_hit(
                "grant_credential_id_length",
                len(credential_id),
                MAX_CREDENTIAL_ID_LENGTH,
                user_id,
            )
            return ErrorResponse(
                message=(
                    f"credential_id is at most {MAX_CREDENTIAL_ID_LENGTH} characters"
                ),
                session_id=session_id,
            )
        provider_slug = (
            cut_to_limit(
                provider.strip().lower(),
                MAX_PROVIDER_SLUG_LENGTH,
                "grant_provider_length",
                user_id,
            )
            or None
        )
        reason = reason.strip()[:300]
        text = (
            f"Grant me the {provider_slug or 'integration'} credential "
            f"(credential_id={credential_id})"
            + (f" so I can {reason}" if reason else "")
            + ". Approve it on my Integrations page, or tell personal AutoPilot "
            f"to run tool:grant_expert_credential for expert {session.expert_id}."
        )
        asked_at = datetime.now(timezone.utc)
        try:
            await chat_db().set_session_pending_question(
                session_id, session.user_id, text, asked_at
            )
        except Exception:
            logger.exception(
                "Could not record credential grant request for session %s",
                session_id,
            )
            return ErrorResponse(
                message=(
                    "Couldn't record the request for the owner right now. "
                    "Try again in a moment."
                ),
                error="request_not_recorded",
                session_id=session_id,
            )
        session.metadata.pending_question = PendingQuestion(
            text=text, asked_at=asked_at
        )
        return CredentialGrantRequestedResponse(
            expert_id=session.expert_id,
            credential_id=credential_id,
            provider=provider_slug,
            message=(
                f"Asked the owner to grant credential {credential_id}. This shows "
                "on Home under Needs You; stop here and wait for their answer."
            ),
            session_id=session_id,
        )
