"""Tests for the workflow-recording MCP tool handlers.

The handlers are thin over recording_skill + the shim's _RecordingProxy;
these tests cover the gating (capability + the approval system's word for a
replay), the start/stop/list lifecycle, the §8 confirmation gate surfaced
through generate/dry_run, and the multi-row dry-run requirement.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ReviewStatus

import backend.copilot.sdk.computer_use_asking as asking
import backend.copilot.sdk.recording_tools as rt
from backend.api.features.local_executor.state import RecordingState
from backend.copilot.gate import chat_rules, held
from backend.copilot.gate.mcp_seam import CallRefused, approved_for
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionMetadata
from backend.copilot.sdk import tool_adapter
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.sdk.computer_use_reviews_harness_test import Reviews
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.local_pc_shim import (
    LocalPCShim,
    ShimConnectionGuard,
    ShimRecordingError,
)
from backend.copilot.tools.recording_models import (
    RecordingReviewApplied,
    RecordingSummary,
    WorkflowRecording,
)


def _parse(result: dict) -> dict:
    return json.loads(result["content"][0]["text"])


def _shim(*, capabilities=("recording", "computer_use")):
    # spec=LocalPCShim so the handler's isinstance(sb, LocalPCShim) gate passes.
    shim = MagicMock(spec=LocalPCShim)
    shim.sandbox_id = "sess-1"
    shim.machine_id = "machine-1"
    shim.display_name = "OFFICE-PC"
    shim.platform = "windows"
    shim.capabilities = list(capabilities)
    shim.capability_set = frozenset(capabilities)
    guard = ShimConnectionGuard(
        generation=1,
        machine_id="machine-1",
        computer_use_driver="cua-driver 0.38.0",
        computer_use_tools=("click", "get_window_state", "type_text"),
    )
    shim.capture_connection_guard.return_value = guard
    shim.connection_guard_matches.return_value = True
    shim.recording = MagicMock()
    shim.recording.effective_route_for = MagicMock(side_effect=lambda _id, route: route)
    shim.computer = MagicMock()
    shim.computer.call = AsyncMock(return_value={"is_error": False, "content": []})
    shim.close_recording = MagicMock()
    return shim


def _install(monkeypatch, shim, *, approved: bool = True):
    """A turn on *shim*. *approved*: the gate let a replay through as
    computer use on that computer, as it does under the user's rule."""
    monkeypatch.setattr(rt, "get_current_sandbox", lambda: shim)
    monkeypatch.setattr(rt, "is_computer_use_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(
        rt,
        "get_execution_context",
        lambda: ("user-1", SimpleNamespace(session_id=shim.sandbox_id)),
    )
    # A chat that asks through the approval system.
    monkeypatch.setattr(asking, "approved_for", lambda _key: approved)
    monkeypatch.setattr(
        rt, "how_this_chat_asks", AsyncMock(return_value="approval_system")
    )
    monkeypatch.setattr(
        rt,
        "get_recording_state",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        rt,
        "list_recording_states",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(rt, "mark_recording_started", AsyncMock())
    monkeypatch.setattr(rt, "mark_recording_stopped", AsyncMock())
    # Fresh per-session state for each test.
    rt._SESSION_STATE.clear()


def _mark_reviewed(shim, recording_id: str) -> None:
    rt.register_recording_reviewed(
        shim,
        recording_id,
        RecordingReviewApplied(recording_id=recording_id, step_count=2),
    )


def _single_row_recording():
    return WorkflowRecording.from_payload(
        {
            "recording_id": "rec_1",
            "steps": [
                {
                    "seq": 1,
                    "action": "fill",
                    "screenshot_ref": "s1",
                    "cursor": [10, 20],
                    "enrichment": {
                        "kind": "dom",
                        "label": "First Name",
                        "selectors": [{"strategy": "id", "value": "#fn"}],
                    },
                    "value": {"raw": "John", "type": "text", "is_parameter": None},
                },
                {
                    "seq": 2,
                    "action": "submit",
                    "screenshot_ref": "s2",
                    "cursor": [30, 40],
                    "enrichment": {"kind": "none", "label": "Save"},
                },
            ],
        }
    )


def _two_field_recording():
    """One row with two fields, First Name and Email, before Save."""
    return WorkflowRecording.from_payload(
        {
            "recording_id": "rec_1",
            "steps": [
                {
                    "seq": seq,
                    "action": "fill",
                    "screenshot_ref": f"s{seq}",
                    "cursor": [10, 20 * seq],
                    "enrichment": {
                        "kind": "dom",
                        "label": label,
                        "selectors": [{"strategy": "id", "value": selector}],
                    },
                    "value": {"raw": raw, "type": "text", "is_parameter": None},
                }
                for seq, label, selector, raw in (
                    (1, "First Name", "#fn", "John"),
                    (2, "Email", "#em", "john@example.com"),
                )
            ]
            + [
                {
                    "seq": 3,
                    "action": "submit",
                    "screenshot_ref": "s3",
                    "cursor": [30, 40],
                    "enrichment": {"kind": "none", "label": "Save"},
                },
            ],
        }
    )


def _two_row_recording():
    def row(seq_off, fn):
        return [
            {
                "seq": seq_off + 1,
                "action": "fill",
                "screenshot_ref": f"s{seq_off}",
                "cursor": [10, 20],
                "enrichment": {
                    "kind": "dom",
                    "label": "First Name",
                    "selectors": [{"strategy": "id", "value": "#fn"}],
                },
                "value": {"raw": fn, "type": "text", "is_parameter": None},
            },
            {
                "seq": seq_off + 2,
                "action": "submit",
                "screenshot_ref": f"s{seq_off}b",
                "cursor": [30, 40],
                "enrichment": {"kind": "none", "label": "Save"},
            },
        ]

    return WorkflowRecording.from_payload(
        {"recording_id": "rec_2", "steps": [*row(0, "John"), *row(2, "Jane")]}
    )


class TestGating:
    @pytest.mark.asyncio
    async def test_no_shim_refuses(self, monkeypatch):
        monkeypatch.setattr(rt, "get_current_sandbox", lambda: None)
        out = await rt._h_record_workflow({"action": "start"})
        assert out["isError"] is True
        assert _parse(out)["code"] == "NO_LOCAL_PC_EXECUTOR"

    @pytest.mark.asyncio
    async def test_missing_capability_refuses(self, monkeypatch):
        shim = _shim(capabilities=("files",))
        _install(monkeypatch, shim)
        out = await rt._h_list_recordings({})
        assert out["isError"] is True
        assert _parse(out)["code"] == "CAPABILITY_NOT_GRANTED"


class TestRecordWorkflowStart:
    @pytest.mark.asyncio
    async def test_start_requests_native_consent(self, monkeypatch):
        shim = _shim()
        shim.recording.start_with_consent = AsyncMock(return_value="rec_1")
        _install(monkeypatch, shim)
        out = await rt._h_record_workflow({"action": "start"})
        assert out["isError"] is False
        shim.recording.start_with_consent.assert_awaited_once_with(
            mode="copilot",
            interpretation_route="extract_then_cloud",
            channels=["floor"],
        )

    @pytest.mark.asyncio
    async def test_start_passes_token_and_tracks_recording(self, monkeypatch):
        shim = _shim()
        shim.recording.start_with_consent = AsyncMock(return_value="rec_1")
        _install(monkeypatch, shim)
        out = await rt._h_record_workflow(
            {
                "action": "start",
                "mode": "copilot",
                "channels": ["floor", "browser"],
            }
        )
        assert out["isError"] is False
        assert _parse(out)["recording_id"] == "rec_1"
        shim.recording.start_with_consent.assert_awaited_once()
        # Tracked in session state for list_recordings.
        listed = _parse(await rt._h_list_recordings({}))
        assert listed["recordings"][0]["recording_id"] == "rec_1"
        assert listed["recordings"][0]["status"] == "recording"

    @pytest.mark.asyncio
    async def test_start_surfaces_shim_consent_error(self, monkeypatch):
        shim = _shim()
        shim.recording.start_with_consent = AsyncMock(
            side_effect=ShimRecordingError("CONSENT_REQUIRED", "bad token")
        )
        _install(monkeypatch, shim)
        out = await rt._h_record_workflow({"action": "start"})
        assert out["isError"] is True
        assert _parse(out)["code"] == "CONSENT_REQUIRED"


def test_session_recording_state_is_lru_bounded():
    rt._SESSION_STATE.clear()
    for index in range(rt._MAX_SESSION_STATES + 1):
        shim = _shim()
        shim.sandbox_id = f"session-{index}"
        rt._state_for(shim)

    assert len(rt._SESSION_STATE) == rt._MAX_SESSION_STATES
    assert "session-0" not in rt._SESSION_STATE


class TestRecordWorkflowStop:
    @pytest.mark.asyncio
    async def test_stop_returns_summary_and_closes_stream(self, monkeypatch):
        shim = _shim()
        shim.recording.stop = AsyncMock(
            return_value=RecordingSummary(
                recording_id="rec_1", step_count=2, duration_seconds=5.0
            )
        )
        _install(monkeypatch, shim)
        out = await rt._h_record_workflow({"action": "stop", "recording_id": "rec_1"})
        assert out["isError"] is False
        assert _parse(out)["summary"]["step_count"] == 2
        shim.close_recording.assert_called_once_with("rec_1")


class TestRecordingSharedState:
    """A recording started or stopped through the tool is saved where every
    worker reads it, as the HTTP routes save theirs."""

    @pytest.mark.asyncio
    async def test_a_start_is_saved_where_every_worker_reads_it(self, monkeypatch):
        """The start lived only in this worker's memory, so another worker's
        list_recordings left it out."""
        shim = _shim()
        shim.recording.start_with_consent = AsyncMock(return_value="rec_1")
        shim.recording.effective_route_for = MagicMock(return_value="local_vlm")
        _install(monkeypatch, shim)

        out = await rt._h_record_workflow({"action": "start", "channels": ["floor"]})

        assert out["isError"] is False
        rt.mark_recording_started.assert_awaited_once_with(
            "sess-1",
            "rec_1",
            mode="copilot",
            interpretation_route="local_vlm",
            channels=["floor"],
        )

    @pytest.mark.asyncio
    async def test_a_start_whose_state_cannot_be_saved_is_stopped(self, monkeypatch):
        shim = _shim()
        shim.recording.start_with_consent = AsyncMock(return_value="rec_1")
        shim.recording.stop = AsyncMock(
            return_value=RecordingSummary(recording_id="rec_1")
        )
        _install(monkeypatch, shim)
        monkeypatch.setattr(
            rt, "mark_recording_started", AsyncMock(side_effect=RuntimeError("down"))
        )

        out = await rt._h_record_workflow({"action": "start"})

        assert out["isError"] is True
        assert _parse(out)["code"] == "RECORDING_STATE_UNAVAILABLE"
        shim.recording.stop.assert_awaited_once_with("rec_1")
        assert _parse(await rt._h_list_recordings({}))["recordings"] == []

    @pytest.mark.asyncio
    async def test_a_stop_is_saved_and_never_sent_twice(self, monkeypatch):
        """A stop saved only here left the shared state saying recording, and
        the machine can't take a second STOP for the same recording."""
        summary = RecordingSummary(recording_id="rec_1", step_count=2)
        shim = _shim()
        shim.recording.stop = AsyncMock(return_value=summary)
        _install(monkeypatch, shim)

        first = await rt._h_record_workflow({"action": "stop", "recording_id": "rec_1"})
        monkeypatch.setattr(
            rt,
            "get_recording_state",
            AsyncMock(
                return_value=RecordingState(
                    recording_id="rec_1", status="stopped", summary=summary.to_dict()
                )
            ),
        )
        again = await rt._h_record_workflow({"action": "stop", "recording_id": "rec_1"})

        assert first["isError"] is False and again["isError"] is False
        rt.mark_recording_stopped.assert_awaited_once_with(
            "sess-1", "rec_1", summary=summary.to_dict()
        )
        shim.recording.stop.assert_awaited_once_with("rec_1")
        assert _parse(again)["summary"]["step_count"] == 2


class TestConcurrentStops:
    @pytest.mark.asyncio
    async def test_a_stop_that_lost_the_race_returns_the_saved_summary(
        self, monkeypatch
    ):
        """Two stops both found no saved summary and both sent STOP; the
        machine refused the second, so that request failed although the
        first had saved the summary."""
        summary = RecordingSummary(recording_id="rec_1", step_count=2)
        shim = _shim()
        shim.recording.stop = AsyncMock(
            side_effect=ShimRecordingError("RECORDING_NOT_FOUND", "no such recording")
        )
        _install(monkeypatch, shim)
        saved = RecordingState(
            recording_id="rec_1", status="stopped", summary=summary.to_dict()
        )
        monkeypatch.setattr(
            rt, "get_recording_state", AsyncMock(side_effect=[None, saved])
        )

        out = await rt._h_record_workflow({"action": "stop", "recording_id": "rec_1"})

        assert out["isError"] is False
        assert _parse(out)["summary"]["step_count"] == 2
        rt.mark_recording_stopped.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_recording_nobody_stopped_is_still_not_found(self, monkeypatch):
        shim = _shim()
        shim.recording.stop = AsyncMock(
            side_effect=ShimRecordingError("RECORDING_NOT_FOUND", "no such recording")
        )
        _install(monkeypatch, shim)

        out = await rt._h_record_workflow({"action": "stop", "recording_id": "rec_1"})

        assert out["isError"] is True
        assert _parse(out)["code"] == "RECORDING_NOT_FOUND"


class TestGenerateSkill:
    @pytest.mark.asyncio
    async def test_shared_review_state_unblocks_separate_executor_process(
        self, monkeypatch
    ):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        monkeypatch.setattr(
            rt,
            "get_recording_state",
            AsyncMock(
                return_value=RecordingState(
                    recording_id="rec_1",
                    status="reviewed",
                    step_count=2,
                )
            ),
        )

        out = await rt._h_generate_skill({"recording_id": "rec_1"})

        assert out["isError"] is False
        assert _parse(out)["recording_id"] == "rec_1"
        shim.recording.fetch.assert_awaited_once_with("rec_1")

    @pytest.mark.asyncio
    async def test_stopped_recording_requires_authoritative_review(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        rt.register_recording_stopped(
            shim,
            "rec_1",
            RecordingSummary(recording_id="rec_1", step_count=2),
        )

        out = await rt._h_generate_skill({"recording_id": "rec_1"})

        assert out["isError"] is True
        assert _parse(out)["code"] == "RECORDING_REVIEW_REQUIRED"
        shim.recording.fetch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_single_row_needs_confirmation(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")
        out = await rt._h_generate_skill({"recording_id": "rec_1"})
        body = _parse(out)
        assert body["needs_confirmation"] is True
        assert body["questions"]
        # Proposed clarifications surfaced for the trust loop.
        assert body["proposed_clarifications"]

    @pytest.mark.asyncio
    async def test_confirmation_unblocks(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")
        out = await rt._h_generate_skill(
            {
                "recording_id": "rec_1",
                "clarifications": {"confirmed_parameters": {"First Name": True}},
            }
        )
        body = _parse(out)
        assert body["needs_confirmation"] is False

    @pytest.mark.asyncio
    async def test_proposed_clarifications_leave_out_a_confirmed_field(
        self, monkeypatch
    ):
        """With confirmation still needed, generate_skill proposed questions
        from the recording alone, so it asked again about a field the answers
        passed in had already confirmed."""
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_two_field_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")
        out = await rt._h_generate_skill(
            {
                "recording_id": "rec_1",
                "clarifications": {"confirmed_parameters": {"First Name": True}},
            }
        )
        body = _parse(out)
        asked = {q["id"] for q in body["proposed_clarifications"]}
        assert body["needs_confirmation"] is True
        assert "param:email" in asked
        assert "param:first_name" not in asked


class TestDryRunSkill:
    @pytest.mark.asyncio
    async def test_dry_run_runs_only_on_the_gates_word_for_computer_use(
        self, monkeypatch
    ):
        """A replay works the mouse and keyboard, so it is computer use on
        that computer: the handler asks the gate's seam about that subject
        and, without its word, replays nothing. It used to read the chat's
        own answer to the dialog that asked."""
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_two_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_2")
        await rt._h_generate_skill({"recording_id": "rec_2"})
        asked: list[str] = []
        monkeypatch.setattr(
            asking, "approved_for", lambda key: asked.append(key) or False
        )

        out = await rt._h_dry_run_skill(
            {
                "recording_id": "rec_2",
                "data_rows": [{"first_name": "Alice"}, {"first_name": "Bob"}],
            }
        )

        assert asked == ["local_pc_computer:use@machine-1"]
        assert out["isError"] is True
        assert _parse(out) == {
            "code": "APPROVAL_REQUIRED",
            "error": (
                "`dry_run_skill` did not run: the call no longer matches what "
                "was approved, so nothing approved it as it stands. Nothing "
                "ran. Make the call again."
            ),
        }
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_where_the_chat_cannot_ask_a_dry_run_says_computer_use_is_off(
        self, monkeypatch
    ):
        """A replay is computer use, which runs only on the user's approval:
        where there is no chat to ask them in it is off, and the dry run says
        so before anyone's word is looked for."""
        shim = _shim()
        _install(monkeypatch, shim)
        monkeypatch.setattr(rt, "how_this_chat_asks", AsyncMock(return_value="cannot"))
        asked: list[str] = []
        monkeypatch.setattr(
            asking, "approved_for", lambda key: asked.append(key) or True
        )

        out = await rt._h_dry_run_skill(_TWO_ROWS)

        assert _parse(out) == {
            "code": "APPROVAL_REQUIRED",
            "error": (
                "`dry_run_skill` did not run. Computer use runs only once the "
                "user has approved it, and this chat cannot ask them: approval "
                "requests are not available here. Nothing the user can switch "
                "on changes that. Tell the user that computer use needs their "
                "approval and that this chat cannot ask for it, as said here, "
                "and offer no other way around it."
            ),
        }
        assert asked == []
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dry_run_refuses_a_user_outside_the_computer_use_rollout(
        self, monkeypatch
    ):
        """Replay drives the mouse and keyboard, so it needs computer use
        turned on for the account, as Otto's own calls do."""
        shim = _shim()
        _install(monkeypatch, shim)
        monkeypatch.setattr(
            rt, "is_computer_use_enabled", AsyncMock(return_value=False)
        )

        out = await rt._h_dry_run_skill(
            {"recording_id": "rec_x", "data_rows": [{"a": 1}]}
        )

        assert out["isError"] is True
        assert _parse(out)["code"] == "COMPUTER_USE_DISABLED"

    @pytest.mark.asyncio
    async def test_dry_run_refuses_a_shim_without_computer_use(self, monkeypatch):
        shim = _shim(capabilities=("recording",))
        _install(monkeypatch, shim)

        out = await rt._h_dry_run_skill(
            {"recording_id": "rec_x", "data_rows": [{"a": 1}]}
        )

        assert out["isError"] is True
        assert _parse(out)["code"] == "CAPABILITY_NOT_GRANTED"

    @pytest.mark.asyncio
    async def test_dry_run_refuses_without_the_input_it_replays(self, monkeypatch):
        """Otto's computer-use calls check the tools the shim offers; replay
        calls the shim directly, so it checks for the ones it replays."""
        shim = _shim()
        shim.capture_connection_guard.return_value = ShimConnectionGuard(
            generation=1,
            machine_id="machine-1",
            computer_use_driver="cua-driver 0.38.0",
            computer_use_tools=("get_window_state",),
        )
        _install(monkeypatch, shim)

        out = await rt._h_dry_run_skill(
            {"recording_id": "rec_x", "data_rows": [{"a": 1}]}
        )

        body = _parse(out)
        assert body["code"] == "CAPABILITY_NOT_GRANTED"
        assert body["details"]["missing"] == ["click", "type_text"]

    @pytest.mark.asyncio
    async def test_dry_run_requires_generated_skill(self, monkeypatch):
        shim = _shim()
        _install(monkeypatch, shim)
        out = await rt._h_dry_run_skill(
            {"recording_id": "rec_x", "data_rows": [{"a": 1}]}
        )
        assert out["isError"] is True
        assert _parse(out)["code"] == "SKILL_NOT_GENERATED"

    @pytest.mark.asyncio
    async def test_dry_run_blocks_unconfirmed_skill(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")
        await rt._h_generate_skill({"recording_id": "rec_1"})  # unconfirmed
        out = await rt._h_dry_run_skill(
            {"recording_id": "rec_1", "data_rows": [{"first_name": "A"}]}
        )
        assert out["isError"] is True
        assert _parse(out)["code"] == "SKILL_NEEDS_CONFIRMATION"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "clarifications",
        [
            {"confirmed_parameters": ["First Name"]},
            {"confirmed_parameters": {"First Name": "yes"}},
            {"data_source_columns": {"First Name": 1}},
        ],
        ids=["list", "string-answer", "number-column"],
    )
    async def test_a_mistyped_confirmation_is_refused_so_it_can_be_fixed(
        self, monkeypatch, clarifications
    ):
        """A map the generator can't read was ignored without a word, so the
        model's answers were lost and the skill still asked for them."""
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")

        out = await rt._h_generate_skill(
            {"recording_id": "rec_1", "clarifications": clarifications}
        )

        assert out["isError"] is True
        body = _parse(out)
        assert body["code"] == "INVALID_ARGUMENT"
        assert "must map each field label to" in body["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "field", ["name", "description", "trigger", "success_criterion"]
    )
    async def test_skill_metadata_that_is_not_text_is_refused(self, monkeypatch, field):
        """The generator raised on a name or a success criterion that wasn't
        text; the model now hears what to send instead."""
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_single_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_1")

        out = await rt._h_generate_skill(
            {"recording_id": "rec_1", "clarifications": {field: ["not", "text"]}}
        )

        assert out["isError"] is True
        body = _parse(out)
        assert body["code"] == "INVALID_ARGUMENT"
        assert f"clarifications.{field} must be text" in body["error"]

    @pytest.mark.asyncio
    async def test_dry_run_requires_rows(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_two_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_2")
        await rt._h_generate_skill({"recording_id": "rec_2"})  # confirmed (2 rows)
        out = await rt._h_dry_run_skill({"recording_id": "rec_2", "data_rows": []})
        assert out["isError"] is True
        assert _parse(out)["code"] == "INVALID_ARGUMENT"

    @pytest.mark.asyncio
    async def test_dry_run_executes_over_rows(self, monkeypatch):
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_two_row_recording())
        _install(monkeypatch, shim)
        _mark_reviewed(shim, "rec_2")
        await rt._h_generate_skill({"recording_id": "rec_2"})
        out = await rt._h_dry_run_skill(
            {
                "recording_id": "rec_2",
                "data_rows": [{"first_name": "Alice"}, {"first_name": "Bob"}],
            }
        )
        body = _parse(out)
        assert out["isError"] is False
        assert body["rows_attempted"] == 2
        assert body["destructive_blocked"] is True  # submit skipped by default
        guard = shim.capture_connection_guard.return_value
        typed = [
            call
            for call in shim.computer.call.await_args_list
            if call.args[0] == "type_text"
        ]
        assert typed
        assert all(call.kwargs["_guard"] == guard for call in typed)
        assert all(
            call.args[1]["target"] == {"kind": "desktop", "display_id": "primary"}
            for call in typed
        )


_TWO_ROWS = {
    "recording_id": "rec_2",
    "data_rows": [{"first_name": "Alice"}, {"first_name": "Bob"}],
}


def _typed(shim) -> list[str]:
    return [
        call.args[1]["text"]
        for call in shim.computer.call.await_args_list
        if call.args[0] == "type_text"
    ]


class TestDryRunAsksThroughTheApprovalSystem:
    """End to end through the real gate, its card, held call and rules and
    the SDK's MCP wrapper (``computer_use_approvals_harness_test``): a dry
    run is computer use on that computer, and asks as a click there does."""

    @pytest.fixture
    def approvals(self):
        with Approvals().in_place() as approvals:
            yield approvals

    @pytest.fixture
    async def dry_run(self, monkeypatch):
        """``dry_run_skill`` as a turn registers it, on a computer with a
        skill ready to replay; the read judge passes every result through."""
        shim = _shim()
        shim.recording.fetch = AsyncMock(return_value=_two_row_recording())
        _install(monkeypatch, shim)
        monkeypatch.setattr(asking, "approved_for", approved_for)
        monkeypatch.setattr(rt, "how_this_chat_asks", asking.how_this_chat_asks)
        monkeypatch.setattr(
            tool_adapter, "release_non_registry_read", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(
            tool_adapter,
            "screen_non_registry_read",
            AsyncMock(side_effect=lambda *args, **_kwargs: args[4]),
        )
        _mark_reviewed(shim, "rec_2")
        await rt._h_generate_skill({"recording_id": "rec_2"})

        def as_otto(mode: str):
            session = ChatSession(
                session_id="sess-1",
                user_id="user-1",
                usage=[],
                started_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
                metadata=ChatSessionMetadata(origin="interactive", autopilot_mode=mode),
                messages=[ChatMessage(role="user", content="try it on two rows")],
            )
            tool_adapter.set_execution_context("user-1", session, sandbox=shim)
            return session, self._handlers()["dry_run_skill"]

        yield shim, as_otto
        tool_adapter.set_execution_context(None, None)

    @staticmethod
    def _handlers() -> dict:
        return tool_adapter.held_call_handlers(
            use_local_pc_computer=False, use_recording=True
        )

    @pytest.mark.parametrize("mode", ["auto", "ask_first"])
    async def test_a_dry_run_asks_on_the_computer_use_card_and_a_yes_covers_the_next(
        self, approvals, dry_run, mode
    ):
        shim, as_otto = dry_run
        session, call = as_otto(mode)

        parked = await call(_TWO_ROWS)

        assert '"type": "approval_required"' in parked["content"][0]["text"]
        assert _typed(shim) == []
        approvals.supervisor.assert_not_awaited()
        (card,) = approvals.rows.values()
        assert card.message == "Use your computer “OFFICE-PC”"
        assert card.payload["subject"]["key"] == "local_pc_computer:use@machine-1"
        assert card.payload["subject"]["name"] == "computer use on “OFFICE-PC”"
        assert card.payload["tool"] == "dry_run_skill"

        await approvals.answer(ReviewStatus.APPROVED, rule="allow")
        delivered: list = []
        async for _status in held.resolve_answered(
            "user-1", session, delivered.append, mcp_handlers=self._handlers()
        ):
            pass

        assert _typed(shim) == ["Alice", "Bob"]
        (late,) = delivered
        assert late.metadata["held_call"]["outcome"] == "approved"
        # The yes was to computer use on that computer: the next dry run runs.
        again = await call({**_TWO_ROWS, "data_rows": [{"first_name": "Cy"}] * 2})
        assert again["isError"] is False
        assert _typed(shim) == ["Alice", "Bob", "Cy", "Cy"]
        assert approvals.rows == {}

    async def test_a_dry_run_in_an_unsupervised_chat_does_not_ask(
        self, approvals, dry_run
    ):
        shim, as_otto = dry_run
        _session, call = as_otto("unsupervised")

        out = await call(_TWO_ROWS)

        assert out["isError"] is False
        assert _typed(shim) == ["Alice", "Bob"]
        assert approvals.rows == {}

    @pytest.fixture
    def reviews(self):
        """An account without the approval system: a call there asks on a
        review card, and nothing a replay returns is held to be read first."""
        with (
            Approvals(turned_on=False).in_place(),
            patch(
                "backend.copilot.gate.reads.screen_mode", AsyncMock(return_value="off")
            ),
            Reviews().in_place() as table,
        ):
            yield table

    @staticmethod
    async def _resume(session, review_id: str) -> dict:
        """Otto's ``resume_capability`` call, as the page asks for it once the
        card is answered."""
        result = await TOOL_REGISTRY["resume_capability"].execute(
            user_id="user-1",
            session=session,
            tool_call_id="call-resume",
            review_id=review_id,
        )
        assert isinstance(result.output, str)
        return json.loads(result.output)

    @pytest.mark.parametrize("mode", ["auto", "ask_first", "unsupervised"])
    async def test_without_the_approval_system_a_dry_run_asks_on_a_review_card(
        self, reviews, dry_run, mode
    ):
        """A replay works the mouse and keyboard, so it is computer use on
        that computer there too: the same subject, the same words, and a yes
        for the rest of the chat covers the next dry run and a click alike."""
        shim, as_otto = dry_run
        session, call = as_otto(mode)

        told = _parse(await call(_TWO_ROWS))

        assert told["type"] == "review_required"
        assert _typed(shim) == []
        (card,) = reviews.waiting()
        assert card.node_id == "copilot-computer-local_pc_computer:use@machine-1"
        assert card.instructions == "Use your computer “OFFICE-PC”"
        assert card.editable is False
        assert card.payload["tool"] == "dry_run_skill"
        assert card.payload["arguments"] == _TWO_ROWS
        assert card.payload["remember"] is True
        assert card.payload["replays"] == "dry_run_skill"

        await reviews.answer()
        resumed = await self._resume(session, told["review_id"])

        assert _typed(shim) == ["Alice", "Bob"]
        assert resumed["type"] == "mcp_tool_output"
        assert resumed["tool_name"] == "dry_run_skill"
        assert resumed["server_url"] == "OFFICE-PC"
        assert json.loads(resumed["result"])["rows_attempted"] == 2
        assert reviews.waiting() == []
        again = await call({**_TWO_ROWS, "data_rows": [{"first_name": "Cy"}] * 2})
        assert again["isError"] is False
        assert _typed(shim) == ["Alice", "Bob", "Cy", "Cy"]

    async def test_a_dry_run_another_resume_took_is_not_replayed_again(
        self, reviews, dry_run
    ):
        """Two resumes of one yes arrive together and the other one took it:
        this one replays nothing."""
        shim, as_otto = dry_run
        session, call = as_otto("auto")
        told = _parse(await call(_TWO_ROWS))
        card = await reviews.answer(remember=False)
        reviews.rows[card.node_exec_id] = card.model_copy(update={"processed": True})

        late = await self._resume(session, told["review_id"])

        assert late["type"] == "error" and late["error"] == "APPROVAL_SPENT"
        assert _typed(shim) == []

    async def test_a_yes_does_not_replay_on_another_computer(self, reviews, dry_run):
        """The card asked about computer use on OFFICE-PC. If the chat works
        on another computer when Otto resumes it, nothing is replayed there."""
        shim, as_otto = dry_run
        session, call = as_otto("auto")
        told = _parse(await call(_TWO_ROWS))
        await reviews.answer(remember=False)
        other = shim.capture_connection_guard.return_value.model_copy(
            update={"machine_id": "machine-2"}
        )
        shim.capture_connection_guard.return_value = other

        refused = await self._resume(session, told["review_id"])

        assert refused["type"] == "error"
        assert refused["message"] == (
            "`dry_run_skill` did not run: the call no longer matches what was "
            "approved, so nothing approved it as it stands. Nothing ran. Make "
            "the call again."
        )
        assert _typed(shim) == []
        assert reviews.rows == {}

    async def test_a_dry_run_that_cannot_replay_opens_no_review_card(
        self, reviews, dry_run
    ):
        """The card is opened once the dry run is known to be one that can
        replay: a skill that was never generated asks nobody."""
        _shim_, as_otto = dry_run
        _session, call = as_otto("auto")

        out = await call({**_TWO_ROWS, "recording_id": "rec_never_generated"})

        assert _parse(out)["code"] == "SKILL_NOT_GENERATED"
        assert reviews.rows == {}

    @pytest.mark.parametrize("mode", ["auto", "unsupervised"])
    async def test_a_dry_run_on_another_computer_than_was_approved_says_so(
        self, approvals, dry_run, mode
    ):
        """The gate ruled on computer use on the computer it read. Another of
        the user's is connected by the time the replay would start, so
        nothing approved it there. This chat can ask, and Otto is not told
        otherwise: the call no longer matches what was approved."""
        shim, as_otto = dry_run
        await chat_rules.set_scoped_rule(
            "team", "user-1", None, "local_pc_computer:use@machine-1", "allow"
        )
        checked_on = shim.capture_connection_guard.return_value
        guards = iter([checked_on])
        shim.capture_connection_guard.side_effect = lambda: next(
            guards, checked_on.model_copy(update={"machine_id": "machine-2"})
        )
        _session, call = as_otto(mode)

        out = await call(_TWO_ROWS)

        assert _parse(out) == {
            "code": "APPROVAL_REQUIRED",
            "error": (
                "`dry_run_skill` did not run: the call no longer matches what "
                "was approved, so nothing approved it as it stands. Nothing "
                "ran. Make the call again."
            ),
        }
        assert _typed(shim) == []
        assert approvals.rows == {}

    async def test_a_dry_run_that_cannot_replay_asks_nobody(
        self, approvals, dry_run, monkeypatch
    ):
        """Refused before the gate, as a computer-use call is: nobody is
        asked to approve a replay that cannot run."""
        shim, as_otto = dry_run
        monkeypatch.setattr(
            rt, "is_computer_use_enabled", AsyncMock(return_value=False)
        )
        _session, call = as_otto("ask_first")

        out = await call(_TWO_ROWS)

        assert _parse(out)["code"] == "COMPUTER_USE_DISABLED"
        assert approvals.rows == {}
        assert _typed(shim) == []


class TestReplaySubject:
    @pytest.mark.asyncio
    async def test_a_dry_run_is_computer_use_on_the_computer_it_replays_on(
        self, monkeypatch
    ):
        shim = _shim()
        _install(monkeypatch, shim)

        subject = await rt.replay_subject(_TWO_ROWS)

        assert subject.key == "local_pc_computer:use@machine-1"
        assert subject.effect.value == "external"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("capabilities", "code"),
        [
            (("computer_use",), "CAPABILITY_NOT_GRANTED"),
            (("recording",), "CAPABILITY_NOT_GRANTED"),
        ],
    )
    async def test_a_computer_that_cannot_replay_is_refused_before_anyone_is_asked(
        self, monkeypatch, capabilities, code
    ):
        _install(monkeypatch, _shim(capabilities=capabilities))

        with pytest.raises(CallRefused) as refused:
            await rt.replay_subject(_TWO_ROWS)

        assert _parse(refused.value.result)["code"] == code
