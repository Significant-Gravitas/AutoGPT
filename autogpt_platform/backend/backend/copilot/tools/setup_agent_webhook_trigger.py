"""Tool for setting up a webhook-triggered preset for a library agent.

Wraps the same logic as the ``POST /presets/setup-trigger`` route so Otto
can set up a webhook trigger end-to-end and hand the user the correct ingress
URL for manual-setup webhooks.

Credential handling splits into two classes:

- The **trigger node's own credential** (the account a provider webhook is
  *registered under*) is surfaced for an explicit choice in the setup card and
  used verbatim — never silently auto-picked.
- All **other agent-body credentials** mirror ``run_agent``: auto-matched, and
  only shown in the card when missing (to connect).
"""

import logging
import uuid
from typing import Any

from prisma.enums import APIKeyPermission

from backend.api.features.library.model import LibraryAgentPreset
from backend.blocks._base import BlockType
from backend.copilot.model import ChatSession
from backend.data.db_accessors import graph_db, library_db, triggers_db
from backend.data.graph import GraphModel, Node
from backend.data.model import Credentials, CredentialsMetaInput
from backend.data.tenancy import ResourceAccess
from backend.util.exceptions import (
    MissingConfigError,
    NotFoundError,
    WebhookRegistrationError,
)
from backend.util.tenancy_urls import library_agent_path

from .base import BaseTool
from .expert_scope import annotate_expert_grants, require_installed_workflow
from .models import (
    ErrorResponse,
    ResponseType,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)
from .utils import (
    build_missing_credentials_from_graph,
    chat_tenancy,
    create_credential_meta_from_match,
    get_or_create_library_agent,
    get_user_credentials,
    match_user_credentials_to_graph,
    own_workflow_outside_tenant,
    workflow_in_another_organization,
)

logger = logging.getLogger(__name__)


def _is_filled(value: Any) -> bool:
    """Whether a trigger-config value counts as provided (non-empty)."""
    return value not in (None, "", {}, [])


class TriggerSetupResponse(ToolResponseBase):
    """Returned when a webhook-triggered preset has been created."""

    type: ResponseType = ResponseType.TRIGGER_SETUP
    preset_id: str
    library_agent_id: str
    library_agent_link: str
    name: str
    is_active: bool
    provider: str
    manual_setup_required: bool
    webhook_url: str | None = None


class TriggerConfigRequiredResponse(ToolResponseBase):
    """Returned when the trigger setup needs values the LLM must collect from the
    user: the trigger block's config (e.g. a GitHub repo + which events to
    subscribe to) and/or the agent's regular graph inputs.

    The values are gathered conversationally rather than via a card, because a
    trigger block's config (event filters etc.) can be arbitrarily structured.
    The LLM should ask the user for the fields in ``config_schema`` /
    ``input_schema`` — never guess — then re-call with ``trigger_config`` and/or
    ``constant_inputs`` filled in.
    """

    type: ResponseType = ResponseType.TRIGGER_CONFIG_REQUIRED
    missing_config: list[str]
    config_schema: dict[str, Any]
    missing_inputs: list[str] = []
    input_schema: dict[str, Any] | None = None
    graph_id: str
    graph_version: int


class SetupAgentWebhookTriggerTool(BaseTool):
    """Set up a webhook-triggered preset for an agent that has a trigger block.

    For manual-setup (generic) webhooks the response includes the ingress URL
    to give to the user. For provider webhooks (e.g. GitHub) the user picks
    which account the webhook is registered under via the inline setup card.
    """

    @property
    def name(self) -> str:
        return "setup_agent_webhook_trigger"

    @property
    def allow_external_use(self):
        # A trigger fires runs, so it needs run permission on top of the write
        return True, [APIKeyPermission.WRITE_LIBRARY, APIKeyPermission.RUN_AGENT]

    @property
    def description(self) -> str:
        return (
            "Set up a webhook trigger for an agent with a webhook trigger block. "
            "The ONLY way to configure one: pass the block's config as "
            "'trigger_config', never by editing the agent's graph. If credentials "
            "are needed it returns a setup card; call again with the 'credentials' "
            "the user picked. The result card shows any webhook URL with a copy "
            "button — point the user there instead of reprinting it."
        )

    @property
    def external_description(self) -> str:
        # An MCP client shows no cards, so its model hands the URL on itself.
        return (
            "Set up a webhook trigger for a workflow with a webhook trigger "
            "block. This is the only way to configure one: pass the block's "
            "config as 'trigger_config', never by editing the workflow. If the "
            "workflow needs an account that isn't connected or chosen yet, the "
            "result lists it under 'setup_info'. When the trigger needs manual "
            "setup, the result has a 'webhook_url': give it to the user to "
            "paste into the service that sends the events."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "library_agent_id": {
                    "type": "string",
                    "description": "Library agent ID (preferred identifier).",
                    "entity": "library_agent",
                },
                "graph_id": {
                    "type": "string",
                    "description": "Agent graph ID (alt to library_agent_id).",
                    "title": "Workflow",
                    "entity": "graph",
                },
                "graph_version": {
                    "type": "integer",
                    "description": "Graph version (used with graph_id).",
                    "title": "Workflow version",
                },
                "name": {
                    "type": "string",
                    "description": "Name for the trigger.",
                },
                "description": {
                    "type": "string",
                    "description": "Optional description for the trigger.",
                },
                "trigger_config": {
                    "type": "object",
                    "description": (
                        "Trigger block config from "
                        "trigger_setup_info.config_schema, e.g. repo + events. "
                        "Set it here, never by editing the trigger node. No "
                        "credential fields. Usually empty for generic webhooks."
                    ),
                    "additionalProperties": True,
                    "title": "Trigger settings",
                },
                "constant_inputs": {
                    "type": "object",
                    "description": (
                        "Graph input values from the agent's input_schema, for "
                        "agents with input nodes beside the trigger block. Ask "
                        "the user for required ones. Not trigger config (use "
                        "trigger_config) or credentials."
                    ),
                    "additionalProperties": True,
                },
                "credentials": {
                    "type": "object",
                    "description": (
                        "Credential selection {field_name: credential_id} from "
                        "the setup card. Pass only when re-calling after it."
                    ),
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["name"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None
        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                error="auth_required",
                session_id=session_id,
            )

        name: str = (kwargs.get("name") or "").strip()
        if not name:
            return ErrorResponse(
                message="A name for the trigger is required.",
                error="missing_argument",
                session_id=session_id,
            )

        graph, error = await self._resolve_graph(user_id, session, kwargs)
        if error:
            return error
        assert graph is not None
        scope_error = await require_installed_workflow(
            user_id,
            session,
            graph_id=graph.id,
            library_agent_id=(kwargs.get("library_agent_id") or "").strip() or None,
            name=graph.name,
        )
        if scope_error is not None:
            return scope_error

        if not (trigger_node := graph.webhook_input_node):
            return ErrorResponse(
                message=(
                    f"Workflow '{graph.name}' has no webhook trigger block, so it "
                    "can't have a webhook trigger. Run or schedule it instead."
                ),
                error="no_webhook_trigger",
                session_id=session_id,
            )

        config_required = self._missing_setup_config(
            graph,
            kwargs.get("trigger_config") or {},
            kwargs.get("constant_inputs") or {},
            session_id,
        )
        if config_required:
            return config_required

        agent_credentials, card = await self._resolve_credentials(
            user_id,
            graph,
            trigger_node,
            kwargs.get("credentials") or {},
            session_id,
            session.expert_id,
        )
        if card:
            return card

        try:
            library_agent = await get_or_create_library_agent(
                graph,
                user_id,
                session.organization_id,
                session.team_id,
            )
            preset = await triggers_db().setup_triggered_preset(
                user_id=user_id,
                graph_id=graph.id,
                graph_version=graph.version,
                name=name,
                description=(kwargs.get("description") or "").strip(),
                trigger_config=kwargs.get("trigger_config") or {},
                constant_inputs=kwargs.get("constant_inputs") or {},
                agent_credentials=agent_credentials,
                expert_id=session.expert_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                # Minted once, so a resend after a lost answer finds the
                # preset this call made, before a second webhook is set up.
                preset_id=str(uuid.uuid4()),
            )
        except (MissingConfigError, ValueError, WebhookRegistrationError) as e:
            return ErrorResponse(
                message=f"Could not set up the trigger: {e}",
                error="trigger_setup_failed",
                session_id=session_id,
            )

        return self._build_success_response(
            preset,
            trigger_node,
            library_agent.id,
            library_agent.organization_id,
            library_agent.team_id,
            session_id,
            session.external_caller,
        )

    async def _resolve_graph(
        self,
        user_id: str,
        session: ChatSession,
        kwargs: dict[str, Any],
    ) -> tuple[GraphModel | None, ErrorResponse | None]:
        """Resolve the target graph from library_agent_id, graph_id, or builder."""
        session_id = session.session_id if session else None
        library_agent_id: str = (kwargs.get("library_agent_id") or "").strip()
        graph_id: str = (kwargs.get("graph_id") or "").strip()
        graph_version: int | None = kwargs.get("graph_version")
        scoped_library_agent = None

        if not library_agent_id and not graph_id:
            builder_graph_id = session.metadata.builder_graph_id
            if builder_graph_id:
                graph_id = builder_graph_id
            else:
                return None, ErrorResponse(
                    message="Provide a library_agent_id or graph_id.",
                    error="missing_argument",
                    session_id=session_id,
                )

        if library_agent_id:
            try:
                library_agent = await library_db().get_library_agent(
                    library_agent_id,
                    user_id,
                    organization_id=session.organization_id,
                    team_id_restriction=session.team_id,
                )
            except NotFoundError:
                return None, ErrorResponse(
                    message=f"Library workflow '{library_agent_id}' not found.",
                    error="library_agent_not_found",
                    session_id=session_id,
                )
            if (library_agent.organization_id, library_agent.team_id) != (
                session.organization_id,
                session.team_id,
            ):
                return None, ErrorResponse(
                    message=f"Library agent '{library_agent_id}' not found.",
                    error="library_agent_not_found",
                    session_id=session_id,
                )
            scoped_library_agent = library_agent
            graph_id = library_agent.graph_id
            graph_version = library_agent.graph_version
        else:
            scoped_library_agent = await library_db().get_library_agent_by_graph_id(
                user_id,
                graph_id,
                graph_version,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
                exact_scope=True,
            )
            if scoped_library_agent and (
                scoped_library_agent.organization_id,
                scoped_library_agent.team_id,
            ) != (session.organization_id, session.team_id):
                scoped_library_agent = None

        org_id, _ = await chat_tenancy(user_id, session)
        # Keyed on the caller's own id: get_graph's org mode is for a
        # membership-verified request context, which a chat does not carry.
        # Sub-graphs are needed to aggregate the full set of required credentials.
        graph = await graph_db().get_graph(
            graph_id,
            graph_version,
            user_id=user_id,
            include_subgraphs=True,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
        # A trigger takes its workflow's org, so one in another org is refused.
        if own_workflow_outside_tenant(graph, user_id, org_id):
            return None, workflow_in_another_organization(session_id)
        if not graph or (
            scoped_library_agent is None
            and (graph.organization_id, graph.team_id)
            != (session.organization_id, session.team_id)
        ):
            return None, ErrorResponse(
                message=f"Workflow '{graph_id}' not found.",
                error="graph_not_found",
                session_id=session_id,
            )
        return graph, None

    def _missing_setup_config(
        self,
        graph: GraphModel,
        trigger_config: dict[str, Any],
        constant_inputs: dict[str, Any],
        session_id: str | None,
    ) -> TriggerConfigRequiredResponse | None:
        """Return a config-required response if setup needs values the caller
        hasn't supplied: required trigger-block config (e.g. a repo + event
        filter) and/or required regular graph inputs (for agents that have input
        nodes alongside the trigger).

        These are collected from the user conversationally — the LLM must ask
        for them and never guess — rather than via the credentials card.
        """
        config_schema = info.config_schema if (info := graph.trigger_setup_info) else {}
        missing_config = [
            name
            for name in config_schema.get("required", [])
            if not _is_filled(trigger_config.get(name))
        ]

        input_schema = graph.input_schema
        if not isinstance(input_schema, dict):
            input_schema = {}
        missing_inputs = [
            name
            for name in input_schema.get("required", [])
            if not _is_filled(constant_inputs.get(name))
        ]

        if not missing_config and not missing_inputs:
            return None
        return TriggerConfigRequiredResponse(
            message=(
                "Before this trigger can be set up, ask the user for the "
                "required values and pass them back — do NOT guess (e.g. don't "
                "invent a repository name). Pass trigger-block config as "
                "`trigger_config` and regular graph inputs as `constant_inputs`. "
                "The required fields and their schemas are below; once you have "
                "the user's answers, call tool:setup_agent_webhook_trigger again "
                "with them filled in."
            ),
            session_id=session_id,
            missing_config=missing_config,
            config_schema=config_schema,
            missing_inputs=missing_inputs,
            input_schema=input_schema or None,
            graph_id=graph.id,
            graph_version=graph.version,
        )

    async def _resolve_credentials(
        self,
        user_id: str,
        graph: GraphModel,
        trigger_node: Node,
        selection: dict[str, str],
        session_id: str | None,
        expert_id: str | None = None,
    ) -> tuple[dict[str, CredentialsMetaInput], SetupRequirementsResponse | None]:
        """Resolve the agent's credentials, or return a setup card to fill them.

        Body credentials are auto-matched (run_agent behaviour). The trigger
        node's own credential is only resolved from an explicit ``selection``,
        so it's always surfaced in the card for the user to pick the account the
        webhook is registered under — never silently auto-picked.

        Returns ``(agent_credentials, None)`` when ready to proceed, or
        ``({}, SetupRequirementsResponse)`` when the user must act first.
        """
        matched, _ = await match_user_credentials_to_graph(
            user_id, graph, expert_id, session_id=session_id
        )
        trigger_cred_key = self._trigger_cred_key(graph, trigger_node)

        effective = dict(matched)
        if selection:
            available = await get_user_credentials(user_id, expert_id)
            effective.update(self._resolve_selection(graph, selection, available))

        # Force the trigger credential into the card until it's explicitly
        # chosen, even when a candidate auto-matched.
        matched_for_card = {
            key: cred
            for key, cred in effective.items()
            if not (key == trigger_cred_key and trigger_cred_key not in selection)
        }
        card_missing = await annotate_expert_grants(
            user_id,
            expert_id,
            build_missing_credentials_from_graph(graph, matched_for_card),
        )
        if card_missing:
            return {}, self._build_card(graph, card_missing, session_id)

        return effective, None

    @staticmethod
    def _trigger_cred_key(graph: GraphModel, trigger_node: Node) -> str | None:
        """Graph-level credential key that maps to the trigger node's own
        credential field (the webhook-registration account). None for manual
        webhooks, which have no credential."""
        return next(
            (
                key
                for key, (_, node_fields, _) in graph.regular_credentials_inputs.items()
                if any(node_id == trigger_node.id for node_id, _ in node_fields)
            ),
            None,
        )

    def _resolve_selection(
        self,
        graph: GraphModel,
        selection: dict[str, str],
        available_creds: list[Credentials],
    ) -> dict[str, CredentialsMetaInput]:
        """Resolve {field: credential_id} the user picked into credential metas,
        validating each against the field's provider/type. Invalid or unknown
        selections are dropped (so the card re-surfaces them)."""
        regular = graph.regular_credentials_inputs
        resolved: dict[str, CredentialsMetaInput] = {}
        for key, cred_id in selection.items():
            if not (entry := regular.get(key)):
                continue
            field_info = entry[0]
            cred = next(
                (
                    c
                    for c in available_creds
                    if c.id == cred_id
                    and c.provider in field_info.provider
                    and c.type in field_info.supported_types
                ),
                None,
            )
            if cred:
                resolved[key] = create_credential_meta_from_match(cred)
        return resolved

    def _build_card(
        self,
        graph: GraphModel,
        missing_credentials: dict[str, Any],
        session_id: str | None,
    ) -> SetupRequirementsResponse:
        """Build the inline credentials setup card (same shape as run_agent)."""
        return SetupRequirementsResponse(
            message=(
                "Choose or connect the account(s) in the card below, then "
                "proceed — connecting happens right here in this card, with no "
                "separate connection step needed first."
            ),
            session_id=session_id,
            setup_info=SetupInfo(
                agent_id=graph.id,
                agent_name=graph.name,
                user_readiness=UserReadiness(
                    has_all_credentials=False,
                    missing_credentials=missing_credentials,
                    ready_to_run=False,
                ),
                requirements={
                    "credentials": list(missing_credentials.values()),
                    "inputs": [],
                    "execution_modes": ["webhook"],
                },
            ),
            graph_id=graph.id,
            graph_version=graph.version,
        )

    def _build_success_response(
        self,
        preset: LibraryAgentPreset,
        trigger_node: Node,
        library_agent_id: str,
        organization_id: str | None,
        team_id: str | None,
        session_id: str | None,
        external_caller: bool,
    ) -> TriggerSetupResponse:
        """Build the success response, surfacing the ingress URL when manual."""
        manual = trigger_node.block.block_type == BlockType.WEBHOOK_MANUAL
        webhook_url = preset.webhook.url if preset.webhook else None
        provider = preset.webhook.provider if preset.webhook else None

        if manual and webhook_url and external_caller:
            # An MCP client has no card to show the URL in, so the text
            # carries it.
            message = (
                f"Trigger '{preset.name}' is set up. Paste this webhook URL into "
                f"your external service (e.g. TypeForm) to finish: {webhook_url}"
            )
        elif manual and webhook_url:
            # User-facing copy only — the card renders the URL itself in a copy
            # box; the tool description tells the model not to reprint it.
            message = (
                f"Trigger '{preset.name}' is set up. Copy the webhook URL below "
                "and paste it into your external service (e.g. TypeForm) to finish."
            )
        else:
            message = (
                f"Trigger '{preset.name}' is set up and registered automatically; "
                "no webhook URL handoff is needed."
            )

        return TriggerSetupResponse(
            message=message,
            session_id=session_id,
            preset_id=preset.id,
            library_agent_id=library_agent_id,
            library_agent_link=library_agent_path(
                library_agent_id,
                organization_id,
                team_id,
            ),
            name=preset.name,
            is_active=preset.is_active,
            provider=provider or "",
            manual_setup_required=manual,
            webhook_url=webhook_url,
        )
