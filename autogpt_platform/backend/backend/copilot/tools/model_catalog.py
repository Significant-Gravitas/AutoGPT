"""Deferred Fal and Replicate tools. Per-call state lives on Jobs, never on the registry singleton."""

import asyncio
import json
import logging
import uuid
from decimal import InvalidOperation
from typing import Any

from pydantic import ValidationError

from backend.blocks._platform_credentials import is_platform_credential
from backend.copilot.constants import COPILOT_SESSION_PREFIX, MAX_TOOL_WAIT_SECONDS
from backend.copilot.context import (
    get_current_permissions,
    get_workspace_manager,
    is_unattended_turn,
)
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import NO_OP, Subject
from backend.copilot.model import ChatSession, chat_of_origin
from backend.copilot.model_catalog.actions import (
    FAL_QUOTE_NOTICE,
    CatalogInput,
    dispatch,
)
from backend.copilot.model_catalog.jobs import QUOTE_EXPIRED, AlreadySubmitted, Jobs
from backend.copilot.model_catalog.providers import (
    Catalog,
    Provider,
)
from backend.copilot.model_catalog.schema import Schema
from backend.copilot.permissions import denied_tool_names, routine_disabled_tools
from backend.copilot.sdk.file_ref import (
    FILE_REF_PREFIX,
    FileRefExpansionError,
    expand_file_refs_in_args,
)
from backend.copilot.tree import MICRODOLLARS_PER_CREDIT
from backend.data.db_accessors import workspace_db
from backend.data.execution import ExecutionContext
from backend.data.model import APIKeyCredentials, CredentialsFieldInfo, CredentialsType
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.providers import ProviderName
from backend.util.exceptions import InsufficientBalanceError
from backend.util.file import parse_workspace_uri, separate_exec_files
from backend.util.request import HTTPClientError, HTTPServerError

from .base import ARGS_BOUND, GATE_APPROVED, GATE_DECIDED, BaseTool, GateInputError
from .expert_scope import annotate_expert_grants
from .helpers import check_paid_action
from .models import (
    ErrorResponse,
    ResponseType,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)
from .utils import (
    build_missing_credentials_from_field_info,
    match_credentials_to_requirements,
)

logger = logging.getLogger(__name__)
FILE_ERROR = "The file could not be read. Select it from your workspace and try again."


class ModelResult(ToolResponseBase):
    type: ResponseType = ResponseType.MODEL_RESULT
    result: Schema


class ModelCatalogTool(BaseTool):
    has_gate_subject = True
    writes_files = True

    def __init__(self, provider: Provider):
        self.provider: Provider = provider
        self.requirements = {
            "credentials": CredentialsFieldInfo[ProviderName, CredentialsType](
                credentials_provider=frozenset([ProviderName(provider)]),
                credentials_types=frozenset(["api_key"]),
                credentials_scopes=None,
            )
        }

    @property
    def name(self) -> str:
        return f"{self.provider}_models"

    @property
    def description(self) -> str:
        return (
            f"Search the {self.provider.title()} model catalog and generate images, video, speech, music, audio and 3D. "
            "Describe, prepare for a quote, run once and check status."
        )

    @property
    def search_keywords(self) -> tuple[str, ...]:
        return (
            "text to video",
            "image to video",
            "image generation",
            "image editing",
            "video generation",
            "text to speech",
            "transcription",
            "generate",
            "video",
            "image",
            "remove background",
        )

    @property
    def parameters(self) -> Schema:
        schema = CatalogInput.model_json_schema()
        schema.pop("title", None)
        for prop in schema["properties"].values():
            prop.pop("title", None)
            prop.pop("default", None)
        return schema

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def spends_platform_money(self) -> bool:
        return True

    async def _connection(self, user_id: str, session: ChatSession) -> str | None:
        permissions = get_current_permissions()
        if permissions and not permissions.is_provider_allowed(self.provider):
            raise GateInputError(f"This chat cannot use {self.provider.title()}.")
        matched, _ = await match_credentials_to_requirements(
            user_id, self.requirements, session.expert_id, session.session_id
        )
        credential = matched.get("credentials")
        return credential.id if credential else None

    async def _uses_platform_key(self, user_id: str, session: ChatSession) -> bool:
        credential = await self._connection(user_id, session)
        return bool(credential and is_platform_credential(credential))

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: Schema
    ) -> Subject:
        if not user_id or session.dry_run:
            return NO_OP
        action = args.get("action")
        if args.get("_file_error"):
            raise GateInputError(FILE_ERROR)
        subject = Subject(
            key=f"tool:{self.name}:{action}",
            name=f"{self.provider.title()} models",
            effect=Effect.WORKSPACE,
        )
        if action == "prepare" and self.provider == "fal":
            funded = args.get("_fal_quote_funded")
            if funded is None:
                funded = await self._uses_platform_key(user_id, session)
            if not funded:
                return subject
            return subject.model_copy(
                update={"effect": Effect.EXTERNAL, "reason": FAL_QUOTE_NOTICE}
            )
        if action != "run":
            return subject
        credential = await self._connection(user_id, session)
        if not credential:
            raise GateInputError("Select the connection used to prepare this request.")
        try:
            price = await Jobs.quote_price(
                _context(user_id, session),
                credential,
                self.provider,
                args.get("request_id"),
            )
        except AlreadySubmitted as exc:
            raise GateInputError(str(exc)) from exc
        except ValueError as exc:
            raise GateInputError(QUOTE_EXPIRED) from exc
        if not is_platform_credential(credential):
            return subject.model_copy(
                update={
                    "effect": Effect.EXTERNAL,
                    "reason": f"{self.provider.title()} will receive the inputs and may bill your connected account directly.",
                }
            )
        return subject.model_copy(update={"estimate": price * MICRODOLLARS_PER_CREDIT})

    async def bind_args(
        self, user_id: str | None, session: ChatSession, args: Schema
    ) -> Schema:
        if not user_id or session.dry_run or args.get("action") != "prepare":
            return args
        if self.provider == "fal":
            # Bind the disclosure decision as well as the inputs. A local
            # preparation must never silently turn into a remote estimate.
            try:
                funded = await self._uses_platform_key(user_id, session)
            except GateInputError:
                funded = False
            args = {**args, "_fal_quote_funded": funded}
        if FILE_REF_PREFIX in json.dumps(args, default=str):
            try:
                args = await expand_file_refs_in_args(args, user_id, session)
            except FileRefExpansionError:
                return {"action": "prepare", "_file_error": True}
        if self.provider != "fal" or "workspace:///" not in json.dumps(
            args.get("inputs"), default=str
        ):
            return args
        manager = await get_workspace_manager(user_id, session.session_id)

        async def pin(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: await pin(v) for k, v in value.items()}
            if isinstance(value, list):
                return [await pin(v) for v in value]
            if isinstance(value, str) and value.startswith("workspace:///"):
                try:
                    file = await manager.get_file_info_by_path(
                        parse_workspace_uri(value).file_ref
                    )
                except (PermissionError, ValueError):
                    return value
                if file:
                    return f"workspace://{file.id}"
            return value

        return {**args, "inputs": await pin(args["inputs"])}

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        def error(message: str) -> ErrorResponse:
            return ErrorResponse(
                message=message, session_id=session.session_id
            ).from_outside()

        if not user_id or session.dry_run:
            return error("Sign in and use a live chat to run models.")
        if kwargs.get("_file_error"):
            return error(FILE_ERROR)
        for key in (GATE_APPROVED, GATE_DECIDED, ARGS_BOUND):
            kwargs.pop(key, None)
        quote_funded = kwargs.pop("_fal_quote_funded", None)
        try:
            data = CatalogInput.model_validate(kwargs)
        except ValidationError:
            return error("Check the model tool arguments with describe_capability.")
        try:
            async with asyncio.timeout(MAX_TOOL_WAIT_SECONDS):
                return await self._invoke(user_id, session, data, quote_funded)
        except InsufficientBalanceError:
            return error("Insufficient credits. Top up your credits to run this model.")
        except (HTTPClientError, HTTPServerError) as exc:
            if exc.status_code in (401, 403):
                advice = (
                    " Check status again with the original request ID. Do not resubmit."
                    if data.action == "status"
                    else ""
                )
                return error(
                    f"{self.provider.title()} denied access (HTTP {exc.status_code}). Check the connection and its permissions.{advice}"
                )
            if data.action == "status":
                return error(
                    f"{self.provider.title()} could not return the request status (HTTP {exc.status_code}). Check the request ID and connection. Do not resubmit."
                )
            return error(
                f"{self.provider.title()} rejected {data.action} (HTTP {exc.status_code}). Check the model and its inputs."
            )
        except (ValidationError, InvalidOperation):
            return error("Could not verify this model's schema, price or job.")
        except ValueError as exc:
            return error(str(exc))
        except Exception as exc:
            logger.warning(
                f"Model {data.action} failed for {self.provider}: {type(exc).__name__}"
            )
            if data.action not in ("run", "status"):
                return error(
                    f"Could not complete {data.action} with {self.provider.title()}. Check the connection and try again."
                )
            return error(
                "Could not complete this request. For a submitted request, check status using the original ID. Do not resubmit."
            )

    async def _invoke(
        self,
        user_id: str,
        session: ChatSession,
        data: CatalogInput,
        quote_funded: bool | None,
    ) -> ToolResponseBase:
        if data.action == "run":
            origin = await chat_of_origin(session.metadata)
            denied = denied_tool_names(get_current_permissions())
            if not origin or (
                origin.origin != "interactive"
                and (
                    origin.origin != "automation"
                    or self.name in denied
                    or origin.text_only_result
                    or not session.expert_id
                    or not routine_disabled_tools(granted=True).issubset(denied)
                )
            ):
                raise ValueError("Run models in a chat or a connected expert routine.")
        if data.action in ("run", "status") and (
            not data.request_id or data.inputs or data.query or data.model_id
        ):
            raise ValueError(
                "Use only action and the prepared request ID. Prepare again to change inputs."
            )
        credential_id = await self._connection(user_id, session)
        if not credential_id:
            return await self._setup(user_id, session)
        try:
            credential = await IntegrationCredentialsManager().get(
                user_id, credential_id, lock=False
            )
        except (ValueError, HTTPClientError):
            return await self._setup(user_id, session)
        if (
            not isinstance(credential, APIKeyCredentials)
            or credential.id != credential_id
            or credential.provider != self.provider
            or credential.is_expired()
        ):
            return await self._setup(user_id, session)
        funded = is_platform_credential(credential_id)
        if quote_funded is not None and quote_funded != funded:
            raise ValueError("The Fal connection changed. Prepare a new request.")
        if funded and data.action == "run":
            hold = await check_paid_action(
                user_id,
                session,
                f"tool:{self.name}",
                self.provider.title(),
                data.model_dump(exclude_defaults=True),
            )
            if hold:
                return hold
        context = _context(user_id, session)
        if data.action not in ("search", "describe"):
            context.workspace_id = (
                await workspace_db().get_or_create_workspace(user_id)
            ).id
        jobs = Jobs(
            Catalog(self.provider, credential.api_key), context, credential_id, funded
        )
        with separate_exec_files(context.graph_exec_id or session.session_id):
            result = await dispatch(jobs, data)
        return ModelResult(
            message=f"{self.provider.title()} model {data.action}",
            result=result,
            session_id=session.session_id,
        ).from_outside(result)

    async def _setup(self, user_id: str, session: ChatSession) -> ToolResponseBase:
        message = f"Choose a {self.provider.title()} connection to continue."
        if is_unattended_turn():
            return ErrorResponse(
                message=message, session_id=session.session_id
            ).from_outside()
        missing = await annotate_expert_grants(
            user_id,
            session.expert_id,
            build_missing_credentials_from_field_info(self.requirements, set()),
        )
        return SetupRequirementsResponse(
            message=message,
            session_id=session.session_id,
            setup_info=SetupInfo(
                agent_id=f"connect_{self.provider}",
                agent_name=self.provider.title(),
                user_readiness=UserReadiness(missing_credentials=missing),
                requirements={
                    "credentials": list(missing.values()),
                    "inputs": [],
                    "execution_modes": [],
                },
            ),
        ).from_outside()


def _context(user_id: str, session: ChatSession) -> ExecutionContext:
    return ExecutionContext(
        user_id=user_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
        expert_id=session.expert_id,
        session_id=session.session_id,
        graph_exec_id=f"{COPILOT_SESSION_PREFIX}{session.session_id}",
        node_exec_id=str(uuid.uuid4()),
    )
