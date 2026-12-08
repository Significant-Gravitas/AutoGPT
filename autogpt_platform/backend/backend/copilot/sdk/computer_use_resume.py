"""``resume_capability`` for a computer-use call the user approved on a
review card (``computer_use_asking``).

The call that runs is the one the row holds, which is what its card showed.
It goes through the handler a direct call goes through, so it meets every
check that call meets (the rollout, the connected computer and what it
offers, the tool list as it reads now) and runs once, only while it is
still the subject the card asked about.

``resume_capability`` is a registry tool, and a registry tool's result
carries its text and one image. So a resumed call hands back the last image
the computer returned, which shows what the call left on screen, and names
how many more there were.
"""

import json
from typing import Any

from pydantic import ValidationError

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_asking import Approval, ComputerUseReview
from backend.copilot.sdk.computer_use_policy import LOCAL_PC_COMPUTER_TOOL
from backend.copilot.sdk.computer_use_tools import resume_computer_call
from backend.copilot.sdk.recording_tools import resume_dry_run
from backend.copilot.tool_display import emit_tool_display_name
from backend.copilot.tool_image import ToolImage
from backend.copilot.tools.capability_gates import gate_denied, gate_denied_error
from backend.copilot.tools.models import (
    ErrorResponse,
    MCPToolOutputResponse,
    ToolResponseBase,
)

_DRY_RUN_TOOL = "dry_run_skill"


async def resume_computer_use(
    review: PendingHumanReviewModel, user_id: str, session: ChatSession
) -> ToolResponseBase:
    """Run the approved call *review* holds and return what it returned."""
    try:
        shown = ComputerUseReview.model_validate(review.payload)
    except ValidationError:
        shown = None
    if shown is None or shown.replays not in (LOCAL_PC_COMPUTER_TOOL, _DRY_RUN_TOOL):
        return ErrorResponse(
            message="Stored review payload is not a computer-use call.",
            session_id=session.session_id,
        ).from_outside()
    # Resuming makes the call, so it answers to this turn's permissions as a
    # direct call would: an approval from an earlier turn is no exemption.
    if gate_denied(shown.replays):
        return gate_denied_error(shown.replays, session.session_id)
    approval = Approval(review_id=review.node_exec_id, user_id=user_id)
    computer = shown.computer or "your computer"
    # The chat's row reads "Resumed <this>", and rewrites it as it would a
    # block's name, so a computer's name is left out of it.
    emit_tool_display_name(shown.tool)
    if shown.replays == LOCAL_PC_COMPUTER_TOOL:
        result = await resume_computer_call(shown.call(), approval)
    else:
        result = await resume_dry_run(shown.call(), approval)
    return _as_response(result, shown.tool, computer, session.session_id)


def _as_response(
    result: dict[str, Any], tool: str, computer: str, session_id: str
) -> ToolResponseBase:
    """The handler's MCP result as a registry tool returns one."""
    blocks = [b for b in result.get("content") or () if isinstance(b, dict)]
    text = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
    images = [b for b in blocks if b.get("type") == "image" and b.get("data")]
    shown = next(
        (image for image in map(_tool_image, reversed(images)) if image is not None),
        None,
    )
    if left_out := len(images) - (shown is not None):
        text += (
            f"\n\n({left_out} more image(s) from this call aren't shown: a result "
            "that waited for approval carries only its last. Take a fresh "
            "screenshot if you need one.)"
        )
    if not result.get("isError"):
        return (
            MCPToolOutputResponse(
                message=f"`{tool}` ran on {computer} after the user approved it.",
                server_url=computer,
                tool_name=tool,
                result=text,
                success=True,
                session_id=session_id,
            )
            # What the computer returned is read from the user's screen.
            .from_outside(text).with_image(shown)
        )
    refusal = _own_error(text)
    if refusal is not None:
        return ErrorResponse(
            message=str(refusal["error"]),
            error=str(refusal["code"]),
            details=refusal.get("details"),
            session_id=session_id,
        ).from_outside()
    # The driver's own verdict on the call, in its words.
    return (
        ErrorResponse(message=text, session_id=session_id)
        .from_outside(text)
        .with_image(shown)
    )


def _own_error(text: str) -> dict[str, Any] | None:
    """The body of an error the handler worded itself
    (``computer_use_results.err``), or None for the driver's own."""
    try:
        body = json.loads(text)
    except ValueError:
        return None
    if isinstance(body, dict) and {"code", "error"} <= body.keys():
        return body
    return None


def _tool_image(block: dict[str, Any]) -> ToolImage | None:
    try:
        return ToolImage.model_validate(
            {"mime_type": block.get("mimeType"), "data_base64": str(block["data"])}
        )
    except ValidationError:
        return None
