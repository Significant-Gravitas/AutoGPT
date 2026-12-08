"""Resume a ``run_capability`` call that paused for human review.

Block reviews replay through the existing ``ContinueRunBlockTool`` path; MCP
reviews (synthetic ``copilot-mcp-`` node ids) replay the stored call.  With
``input_overrides`` the call is re-issued as a fresh run with the merged
input, so every gate (credentials, review, spend) is evaluated again rather
than trusting the stored approval for different data.
"""

import logging
from typing import Any

from prisma.enums import ReviewStatus

from backend.blocks import get_block
from backend.blocks.mcp.helpers import server_host
from backend.copilot.capabilities.mcp_review import (
    MCPReviewPayload,
    is_mcp_review_id,
    open_mcp_review,
)
from backend.copilot.constants import (
    COMPUTER_USE_NODE_PREFIX,
    COPILOT_NODE_PREFIX,
    SPEND_REVIEW_MARKER,
    parse_node_id_from_exec_id,
)
from backend.copilot.model import ChatSession
from backend.copilot.permissions import BLOCK_GATE, MCP_GATE
from backend.copilot.tool_display import emit_tool_display_name
from backend.data.db_accessors import review_db
from backend.util.json import same_json

from .base import BaseTool
from .capability_gates import gate_denied, gate_denied_error
from .continue_run_block import ContinueRunBlockTool, refuse_disabled_block, run_claimed
from .helpers import block_run_refusal
from .models import ErrorResponse, ReviewRequiredResponse, ToolResponseBase
from .review_card import review_card_location
from .run_block import RunBlockTool
from .run_mcp_tool import RunMCPToolTool

logger = logging.getLogger(__name__)


class ResumeCapabilityTool(BaseTool):
    digest_large_output = True

    @property
    def name(self) -> str:
        return "resume_capability"

    @property
    def description(self) -> str:
        return (
            "Resume a run_capability call that returned review_required, after the "
            "user approved it. Pass the review_id. input_overrides re-runs the call "
            "with changed input instead (it may ask for approval again)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "review_id": {
                    "type": "string",
                    "description": "review_id from the review_required response.",
                },
                "input_overrides": {
                    "type": "object",
                    "description": "Fields to change before re-running.",
                },
            },
            "required": ["review_id"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        review_id: str = "",
        input_overrides: dict[str, Any] | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        review_id = (review_id or "").strip()
        session_id = session.session_id
        if not review_id:
            return ErrorResponse(
                message="Please provide a review_id", session_id=session_id
            ).from_outside()
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            ).from_outside()
        if input_overrides is not None and not isinstance(input_overrides, dict):
            return ErrorResponse(
                message="input_overrides must be an object", session_id=session_id
            ).from_outside()
        if SPEND_REVIEW_MARKER in review_id:
            # A spend approval releases an expert's budget; there is no block
            # behind it to re-run, and parsing one out of the id fails.
            return ErrorResponse(
                message=(
                    "That review is a spend approval, not a paused capability. "
                    "It releases an expert's budget once the user approves it, "
                    "and there is nothing here to resume."
                ),
                session_id=session.session_id,
            ).from_outside()
        # Resuming runs the capability, so it answers to the gate the run
        # would have. Permissions, hidden tools and the turn envelope are all
        # rebuilt per turn, and an approval from an earlier turn is not a
        # standing exemption from the permissions of this one.
        if is_mcp_review_id(review_id):
            if gate_denied(MCP_GATE):
                return gate_denied_error("MCP servers", session_id)
            return await _resume_mcp(review_id, user_id, session, input_overrides)
        if review_id.startswith(COMPUTER_USE_NODE_PREFIX):
            return await _resume_computer_use(
                review_id, user_id, session, input_overrides
            )
        if gate_denied(BLOCK_GATE):
            return gate_denied_error("blocks", session_id)
        if input_overrides:
            return await _rerun_block(review_id, user_id, session, input_overrides)
        return await ContinueRunBlockTool()._execute(
            user_id, session, review_id=review_id
        )


async def _load_approved_review(
    review_id: str, user_id: str, session: ChatSession
) -> Any | ErrorResponse:
    session_id = session.session_id
    reviews = await review_db().get_reviews_by_node_exec_ids([review_id], user_id)
    review = reviews.get(review_id)
    if not review:
        return ErrorResponse(
            message=(
                f"Review '{review_id}' not found or already executed. It may have "
                "been consumed by an earlier resume_capability call."
            ),
            session_id=session_id,
        ).from_outside()
    if review.session_id != session_id:
        return ErrorResponse(
            message="Review does not belong to this session.", session_id=session_id
        ).from_outside()
    if review.status == ReviewStatus.WAITING:
        return ErrorResponse(
            message="Review has not been approved yet. Wait for the user to approve it.",
            session_id=session_id,
        ).from_outside()
    if review.status == ReviewStatus.REJECTED:
        return ErrorResponse(
            message="Review was rejected. The capability will not run.",
            session_id=session_id,
        ).from_outside()
    return review


async def _resume_mcp(
    review_id: str,
    user_id: str,
    session: ChatSession,
    input_overrides: dict[str, Any] | None,
) -> ToolResponseBase:
    review = await _load_approved_review(review_id, user_id, session)
    if isinstance(review, ErrorResponse):
        return review
    stored = review.payload if isinstance(review.payload, dict) else {}
    try:
        payload = MCPReviewPayload.model_validate(stored)
    except ValueError:
        return ErrorResponse(
            message="Stored review payload is not an MCP call.",
            session_id=session.session_id,
        ).from_outside()
    arguments = {**payload.arguments, **(input_overrides or {})}
    if not same_json(arguments, payload.arguments):
        # The user approved one call, not a family of them. This review only
        # exists because the original call needed approving, so the changed
        # call needs approving too. Re-deriving that from the live catalog
        # instead would mean a server added to it since approval turns the
        # replay -- which a prompt injection can steer -- into an unreviewed
        # call on arguments nobody ever saw.
        host = server_host(payload.server_url)
        fresh = MCPReviewPayload(
            server_url=payload.server_url, tool=payload.tool, arguments=arguments
        )
        new_id = await open_mcp_review(
            user_id=user_id,
            session_id=session.session_id,
            host=host,
            payload=fresh,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
        return ReviewRequiredResponse(
            message=(
                f"The arguments changed since the user approved "
                f"'{payload.tool}' on {host}, so it needs approving again. "
                f"Tell the user what changed; after they approve, call "
                f"resume_capability(review_id='{new_id}'). "
                f"{review_card_location(session.metadata)}"
            ),
            session_id=session.session_id,
            block_id=payload.server_url,
            block_name=f"{host}/{payload.tool}",
            review_id=new_id,
            input_data=fresh.model_dump(),
        ).from_outside()
    # Named as run_capability names an MCP call: "<host>: <tool>".
    emit_tool_display_name(f"{server_host(payload.server_url)}: {payload.tool}")
    return await run_claimed(
        review_id,
        user_id,
        session,
        lambda: RunMCPToolTool()._execute(
            user_id,
            session,
            server_url=payload.server_url,
            tool_name=payload.tool,
            tool_arguments=arguments,
        ),
    )


async def _resume_computer_use(
    review_id: str,
    user_id: str,
    session: ChatSession,
    input_overrides: dict[str, Any] | None,
) -> ToolResponseBase:
    """A computer-use call approved on its review card
    (``sdk/computer_use_asking``)."""
    # The computer-use modules import this package, so they cannot be
    # imported while it is being imported.
    from backend.copilot.sdk.computer_use_resume import resume_computer_use

    if input_overrides:
        return ErrorResponse(
            message=(
                "The user approved the call their card showed, and "
                "input_overrides would run another. Resume it as it is, or "
                "make the changed call again, which asks them about it."
            ),
            session_id=session.session_id,
        ).from_outside()
    review = await _load_approved_review(review_id, user_id, session)
    if isinstance(review, ErrorResponse):
        return review
    return await resume_computer_use(review, user_id, session)


async def _rerun_block(
    review_id: str,
    user_id: str,
    session: ChatSession,
    input_overrides: dict[str, Any],
) -> ToolResponseBase:
    review = await _load_approved_review(review_id, user_id, session)
    if isinstance(review, ErrorResponse):
        return review
    block_id = parse_node_id_from_exec_id(review_id).removeprefix(COPILOT_NODE_PREFIX)
    block = get_block(block_id)
    if block is not None and block.disabled:
        return await refuse_disabled_block(
            block, review_id, user_id, session.session_id
        )
    # Before the claim, as on the plain resume: a refusal keeps the approval,
    # and a parallel resume never finds it held by a run that won't happen.
    if block is not None and (
        refusal := block_run_refusal(block, block_id, session.session_id)
    ):
        return refusal
    stored = review.payload if isinstance(review.payload, dict) else {}
    return await run_claimed(
        review_id,
        user_id,
        session,
        lambda: RunBlockTool()._execute(
            user_id,
            session,
            block_id=block_id,
            input_data={**stored, **input_overrides},
        ),
    )
