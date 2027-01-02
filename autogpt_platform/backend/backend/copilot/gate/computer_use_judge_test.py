"""On the person's own computer the tuned judge decides computer use, which it is told
of, and nothing else there: a command stays the gate's own judge's, and so does any other
outward call."""

from unittest.mock import patch

from backend.blocks.email_block import SendEmailBlock
from backend.copilot.context import LocalPCExecutorMarker
from backend.copilot.gate.declined_harness_test import WHY, playing
from backend.copilot.gate.outward_harness_test import OutwardChat
from backend.copilot.gate.seen_page import Control
from backend.copilot.gate.subject import block_subject
from backend.copilot.sdk.computer_use_approval import Computer, Place, use_subject
from backend.copilot.sdk.computer_use_seen import Look, Seen
from backend.copilot.sdk.computer_use_told import computer_told

_ON_THE_PC = "backend.copilot.gate.deciding.get_current_sandbox"
_PC = Computer(place=Place(machine_id="machine-1"), name="OFFICE-PC")
_SEEN = Seen(
    looks=(
        Look(snapshot="s1", elements={"s1:4": Control(role="Button", label="Send")}),
    )
)
_CLICK = use_subject(_PC, computer_told("click", {"element_token": "s1:4"}, _SEEN, _PC))


async def test_a_click_is_the_tuned_judges_and_a_command_the_gates_own():
    chat = OutwardChat()
    chat.tool.subject = _CLICK
    with playing(chat), patch(_ON_THE_PC, return_value=LocalPCExecutorMarker()):
        clicked = await chat.send()
        shipped = await chat.tell()

    assert (clicked["message"], chat.asked) == ("sent", 1)
    assert '- It will click the button "Send".' in chat.sonnet_read[1]
    assert shipped["reason"] == WHY
    assert chat.supervisor.await_count == 1


async def test_any_other_outward_call_there_keeps_the_rule_that_asks():
    chat = OutwardChat()
    chat.tool.subject = block_subject(SendEmailBlock(), {})
    with playing(chat), patch(_ON_THE_PC, return_value=LocalPCExecutorMarker()):
        await chat.send()

    assert chat.asked == 0
    assert (
        chat.card()["reason"] == "Runs Send Email, which reaches outside the platform."
    )
