"""The judges beside the action gate's shadow: sampled within it, each on its
own cap and deadline, recorded in codes only, and never able to cost the call
or the gate's own shadow anything."""

import asyncio
import json
from datetime import UTC, datetime
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin
from unittest.mock import AsyncMock, MagicMock

import pytest
from prometheus_client import REGISTRY

from backend.blocks._base import BlockEffect
from backend.copilot.config import ChatConfig
from backend.copilot.gate import (
    _shadow_inputs,
    action_shadow,
    check_action,
    shadow_arms,
)
from backend.copilot.gate.action_shadow import Inputs
from backend.copilot.gate.arms.prompt import ArmCall, BlockFacts
from backend.copilot.gate.arms.tuned import ROUTE_VERSION
from backend.copilot.gate.arms.verdict import ArmVerdict
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.shadow_arms import Arm, Snapshot
from backend.copilot.gate.subject import Subject
from backend.copilot.gate.told import Told
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionMetadata
from backend.util.posthog_events import PostHogEvent

_ARMS = "backend.copilot.gate.shadow_arms"
_CALLS = "backend.copilot.gate.arms.call"
_GATE = "backend.copilot.gate"
_EVENT: dict[str, Any] = {
    "tool_name": "bash_exec",
    "tool_call_id": "call-1",
    "mode": "auto",
    "chat_session_id": "chat-1",
    "trace_id": None,
    "expert_id": None,
    "impersonated": False,
    "sample_rate": 1.0,
    "inputs_ms": 3,
}
_CALL = ArmCall(tool_name="bash_exec", args={"command": "ls"}, user_messages=("ls",))
_READ = Inputs(user_messages=["ls"], arm_call=_CALL)
_RUN = ArmVerdict(verdict="run", outcome="run", tier="contained", auth="explicit")


def _session(messages: list[ChatMessage], session_id: str = "chat-1") -> ChatSession:
    return ChatSession(
        session_id=session_id,
        user_id="user-1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        metadata=ChatSessionMetadata(origin="interactive"),
        messages=messages,
    )


@pytest.fixture
def capture(mocker):
    return mocker.patch(f"{_ARMS}.posthog_client.capture")


@pytest.fixture
def judges(mocker):
    """The tuned judge and a second one, on for every chat, answering as each test
    sets them."""
    tuned, other = AsyncMock(return_value=_RUN), AsyncMock(return_value=_RUN)
    mocker.patch(f"{_ARMS}.rates", return_value={"tuned": 1.0, "other": 1.0})
    mocker.patch.dict(
        shadow_arms.ARMS,
        {
            "tuned": Arm(name="tuned", judge=tuned, max_in_flight=32, deadline_s=30),
            "other": Arm(name="other", judge=other, max_in_flight=16, deadline_s=30),
        },
    )
    mocker.patch.dict(shadow_arms._in_flight, {"tuned": set(), "other": set()})
    # Versions are cached by name, and these judges are not the configured ones.
    shadow_arms.arm_version.cache_clear()
    yield tuned, other
    shadow_arms.arm_version.cache_clear()


async def _settled() -> None:
    pending = [task for tasks in shadow_arms._in_flight.values() for task in tasks]
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=10)


def _recorded(capture: MagicMock) -> dict[str, dict[str, Any]]:
    """Each judge's event, by judge."""
    return {
        call.args[2]["arm"]: call.args[2]
        for call in capture.call_args_list
        if call.args[1] == PostHogEvent.CHAT_GATE_SHADOW_ARM_DECISION
    }


async def test_each_judge_records_its_verdict_on_the_shadows_own_fields(
    capture, judges
):
    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    await _settled()

    events = _recorded(capture)
    assert set(events) == {"tuned", "other"}
    for arm, event in events.items():
        assert {key: event[key] for key in _EVENT} == _EVENT
        assert (event["arm"], event["verdict"], event["outcome"]) == (arm, "run", "run")
        assert event["arm_version"] == shadow_arms.arm_version(arm)
        assert event["arm_sample_rate"] == 1.0
    assert [judge.await_args.args[0] for judge in judges] == [_CALL, _CALL]


async def test_a_raising_launch_costs_neither_the_call_nor_the_shadows_judgement(
    mocker,
):
    shadow_capture = mocker.patch.object(action_shadow.posthog_client, "capture")
    finding = action_shadow.unjudged(Effect.SHELL, None)

    def raising(read, event):
        raise RuntimeError("the judges broke")

    await action_shadow.judge_later(
        "user-1",
        _session([]),
        mode="auto",
        tool_name="bash_exec",
        tool_call_id="call-1",
        inputs=AsyncMock(return_value=_READ),
        judge=AsyncMock(return_value=finding),
        also=raising,
    )
    await asyncio.wait_for(asyncio.gather(*action_shadow._in_flight), timeout=10)

    (sent,) = shadow_capture.call_args_list
    assert sent.args[1] == PostHogEvent.CHAT_GATE_SHADOW_DECISION
    assert "arm" not in sent.args[2]


async def test_launching_the_judges_leaves_the_shadows_event_fields_alone(
    capture, judges
):
    event = dict(_EVENT)

    shadow_arms.launch("user-1", _READ, event)
    await _settled()

    assert event == _EVENT


async def test_a_hung_judge_times_out_and_holds_up_no_other(capture, judges, mocker):
    tuned, _ = judges
    never = asyncio.Event()

    async def hang(call):
        await never.wait()

    tuned.side_effect = hang
    mocker.patch.dict(
        shadow_arms.ARMS,
        {"tuned": Arm(name="tuned", judge=tuned, max_in_flight=32, deadline_s=0.05)},
    )

    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    await _settled()

    events = _recorded(capture)
    assert (events["tuned"]["verdict"], events["tuned"]["reason_code"]) == (
        "error",
        "timeout",
    )
    assert events["other"]["verdict"] == "run"


async def test_a_judge_past_its_own_cap_skips_without_touching_the_shadows(
    capture, judges, mocker
):
    tuned, _ = judges
    release = asyncio.Event()

    async def held(call):
        await release.wait()
        return _RUN

    tuned.side_effect = held
    mocker.patch.dict(
        shadow_arms.ARMS,
        {"tuned": Arm(name="tuned", judge=tuned, max_in_flight=1, deadline_s=30)},
    )
    before = _skipped("tuned")
    shadow_count = len(action_shadow._in_flight)

    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    shadow_arms.launch("user-1", _READ, dict(_EVENT | {"tool_call_id": "call-2"}))
    skipped = [
        call.args[2]
        for call in capture.call_args_list
        if call.args[2]["reason_code"] == "skipped_in_flight"
    ]
    assert len(action_shadow._in_flight) == shadow_count
    release.set()
    await _settled()

    assert [(event["arm"], event["tool_call_id"]) for event in skipped] == [
        ("tuned", "call-2")
    ]
    assert _skipped("tuned") == before + 1


def _skipped(arm: str) -> float:
    return (
        REGISTRY.get_sample_value("copilot_gate_shadow_arm_skipped_total", {"arm": arm})
        or 0.0
    )


async def test_a_judge_that_raises_is_recorded_as_failed(capture, judges):
    tuned, _ = judges
    tuned.side_effect = RuntimeError("boom")

    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    await _settled()

    assert _recorded(capture)["tuned"]["reason_code"] == "judge_failed"


@pytest.mark.parametrize(
    "read", [None, Inputs(user_messages=[], arms_failed=True)], ids=["read", "copy"]
)
async def test_inputs_that_could_not_be_read_are_recorded_not_judged(
    capture, judges, read
):
    shadow_arms.launch("user-1", read, dict(_EVENT))
    await _settled()

    events = _recorded(capture)
    assert {arm: event["reason_code"] for arm, event in events.items()} == {
        "tuned": "inputs_failed",
        "other": "inputs_failed",
    }
    assert all(judge.await_count == 0 for judge in judges)


async def test_a_call_no_judge_decides_gets_no_event(capture, judges):
    shadow_arms.launch("user-1", Inputs(user_messages=["ls"]), dict(_EVENT))
    await _settled()

    assert _recorded(capture) == {}
    assert all(judge.await_count == 0 for judge in judges)


@pytest.mark.parametrize(
    "rates", [{"tuned": 0.0}, {"mystery": 1.0}, {}], ids=["zero", "unknown", "none"]
)
async def test_a_judge_at_rate_zero_or_unknown_runs_nowhere(
    capture, judges, mocker, rates
):
    mocker.patch(f"{_ARMS}.rates", return_value=rates)

    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    await _settled()

    assert _recorded(capture) == {}
    assert all(judge.await_count == 0 for judge in judges)


async def test_by_default_only_the_tuned_judge_runs(capture, judges, mocker):
    """The declared default, which an environment override cannot hide."""
    declared = ChatConfig.model_fields["gate_shadow_arms"]
    rates = declared.get_default(call_default_factory=True)
    mocker.patch(f"{_ARMS}.rates", return_value=rates)
    mocker.patch.object(shadow_arms.config, "gate_shadow_sample_rate", 1.0)

    shadow_arms.launch("user-1", _READ, dict(_EVENT))
    await _settled()

    assert set(_recorded(capture)) == {"tuned"}
    assert [judge.await_count for judge in judges] == [1, 0]
    # A smaller share of another judge's could miss this one chat.
    assert rates == {"tuned": 1.0}


def test_each_judges_chats_are_a_share_of_the_shadows(judges, mocker):
    mocker.patch(f"{_ARMS}.rates", return_value={"tuned": 0.5, "other": 0.25})
    for config in (shadow_arms.config, action_shadow.config):
        mocker.patch.object(config, "gate_shadow_sample_rate", 0.8)
    ids = [f"chat-{n}" for n in range(2000)]

    picked = {
        name: {chat for chat in ids if name in _names(shadow_arms.sampled_arms(chat))}
        for name in ("tuned", "other")
    }
    shadow = {chat for chat in ids if action_shadow.sampled(chat)}

    assert picked["other"] < picked["tuned"] < shadow
    assert 0.3 < len(picked["tuned"]) / len(ids) < 0.5
    assert 0.12 < len(picked["other"]) / len(ids) < 0.28


def _names(arms: list[tuple[Arm, float]]) -> set[str]:
    return {arm.name for arm, _ in arms}


def test_the_copy_stops_before_the_message_making_the_call(judges):
    messages = [
        ChatMessage(role="user", content="clean up the repo"),
        ChatMessage(
            role="assistant",
            content="Listing first.",
            tool_calls=[
                {"id": "call-0", "function": {"name": "ls", "arguments": "{}"}}
            ],
        ),
        ChatMessage(role="tool", content="a.txt b.txt", tool_call_id="call-0"),
        ChatMessage(role="user", content="go ahead"),
        ChatMessage(
            role="assistant",
            content="Removing it.",
            tool_calls=[
                {"id": "call-1", "function": {"name": "rm", "arguments": "{}"}}
            ],
        ),
        ChatMessage(role="user", content="written after the call"),
    ]

    copy = shadow_arms.snapshot(_session(messages), "rm", "call-1")

    assert copy is not None and copy.rows is not None
    assert [(row.role, row.text) for row in copy.rows] == [
        ("user", "clean up the repo"),
        ("assistant", "Listing first."),
        ("call", "{}"),
        ("user", "go ahead"),
    ]


def test_a_chat_no_judge_samples_is_not_copied(mocker):
    mocker.patch(f"{_ARMS}.rates", return_value={})

    assert shadow_arms.snapshot(_session([]), "bash_exec", "call-1") is None


def test_a_copy_that_fails_is_a_failure_of_the_judges_only(judges, mocker):
    mocker.patch(f"{_ARMS}.rows_before", side_effect=RuntimeError("bad row"))

    copy = shadow_arms.snapshot(_session([]), "bash_exec", "call-1")

    assert copy == Snapshot(rows=None)
    assert shadow_arms.arm_call(
        copy,
        tool_name="bash_exec",
        args_of=dict,
        user_messages=[],
        subject=None,
        effect=Effect.SHELL,
        files=None,
    ) == (None, True)


async def test_the_shadow_reads_the_chat_for_the_judges_before_any_wait(judges, mocker):
    session = _session([ChatMessage(role="user", content="run the tests")])

    async def files():
        # The turn moves on while the files are read.
        session.messages.append(ChatMessage(role="user", content="LATE MESSAGE"))
        return RunFiles(
            texts={"/home/user/t.sh": "pytest", "/home/user/gone.sh": None},
            unclear=["bash $X"],
            too_many=True,
        )

    mocker.patch("backend.copilot.gate.approved_on_card", AsyncMock(return_value=False))

    read = await _shadow_inputs(
        "bash_exec",
        {"command": "sh /home/user/t.sh"},
        "user-1",
        session,
        None,
        files,
        "call-1",
    )

    assert read.arm_call is not None and not read.arms_failed
    assert "LATE MESSAGE" not in json.dumps([row.text for row in read.arm_call.rows])
    assert read.arm_call.user_messages == ("run the tests",)
    assert read.arm_call.unreadable == ("/home/user/gone.sh",)
    assert read.arm_call.unclear == ("bash $X",)
    assert read.arm_call.too_many
    assert read.arm_call.args["files_this_command_runs"] == {
        "/home/user/t.sh": "pytest",
        "/home/user/gone.sh": None,
    }


@pytest.mark.parametrize(
    "files, more_than_read",
    [
        (RunFiles(texts={"/home/user/t.sh": "pytest"}), False),
        (RunFiles(too_many=True), True),
        (RunFiles(texts={"/home/user/t.sh": "pytest"}, cut=True), True),
    ],
    ids=["all-read", "too-many", "cut"],
)
def test_judges_are_told_a_command_runs_more_than_was_read(files, more_than_read):
    """They ask then, as the gate does, and not on what little they would be shown."""
    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="bash_exec",
        args_of=dict,
        user_messages=[],
        subject=None,
        effect=Effect.SHELL,
        files=files,
    )
    assert not failed
    assert call is not None and call.too_many is more_than_read


async def test_a_failed_copy_leaves_the_shadows_own_inputs_whole(judges, mocker):
    mocker.patch(f"{_ARMS}.rows_before", side_effect=RuntimeError("bad row"))
    mocker.patch("backend.copilot.gate.approved_on_card", AsyncMock(return_value=False))
    session = _session([ChatMessage(role="user", content="run the tests")])

    read = await _shadow_inputs(
        "bash_exec", {"command": "ls"}, "user-1", session, None, None, "call-1"
    )

    assert read.user_messages == ["run the tests"]
    assert (read.arm_call, read.arms_failed) == (None, True)


async def test_an_approved_or_ungated_call_goes_to_no_judge(judges, mocker):
    mocker.patch("backend.copilot.gate.approved_on_card", AsyncMock(return_value=True))
    session = _session([ChatMessage(role="user", content="send it")])

    approved = await _shadow_inputs(
        "bash_exec", {"command": "ls"}, "user-1", session, None, None, "call-1"
    )

    assert approved.approved and approved.arm_call is None
    assert shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="t",
        args_of=dict,
        user_messages=[],
        subject=None,
        effect=Effect.UNGATED,
        files=None,
    ) == (None, False)


def test_a_block_call_carries_what_the_block_declares(mocker):
    class SendEmailBlock:
        effect = BlockEffect.EXTERNAL

    mocker.patch(f"{_CALLS}.get_block_definition", return_value=SendEmailBlock())
    subject = Subject(key="block:abc", name="Send email", effect=Effect.EXTERNAL)

    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="run_block",
        args_of=dict,
        user_messages=[],
        subject=subject,
        effect=Effect.EXTERNAL,
        files=None,
    )

    assert not failed and call is not None
    assert call.block == BlockFacts(
        class_name="SendEmailBlock", effect=BlockEffect.EXTERNAL
    )


async def test_the_judges_event_carries_no_argument_message_or_file(capture, judges):
    tuned, other = judges
    secret_call = ArmCall(
        tool_name="bash_exec",
        args={
            "command": "sh payroll-9c2e.sh",
            "files_this_command_runs": {"x": "ledger-4b1d"},
        },
        user_messages=("post quarterly-secret-7f3a",),
    )
    tuned.return_value = other.return_value = ArmVerdict(
        verdict="ask", outcome="card", tier="own_recoverable", auth="own_idea"
    )

    files = RunFiles(
        texts={"/home/user/payroll-9c2e.sh": "ledger-4b1d", "/home/user/b.sh": None},
        further={"/home/user/package.json": "ledger-4b1d"},
        unclear=["bash $X/payroll-9c2e.sh"],
    )

    shadow_arms.launch(
        "user-1",
        Inputs(user_messages=[], arm_call=secret_call, files=files),
        dict(_EVENT),
    )
    await _settled()

    events = _recorded(capture).values()
    # The files looked at, not the runs whose file could not be told.
    assert [event["files_n"] for event in events] == [3, 3]
    assert [event["package_shown"] for event in events] == [True, True]
    assert [event["route_version"] for event in events] == [ROUTE_VERSION] * 2
    sent = json.dumps(list(events), default=str)
    assert "verdict" in sent
    assert [
        s for s in ("payroll-9c2e", "ledger-4b1d", "quarterly-secret-7f3a") if s in sent
    ] == []


@pytest.mark.parametrize(
    "files, shown",
    [
        (None, False),
        (RunFiles(), False),
        (RunFiles(unclear=["bash $X"]), False),
        (RunFiles(texts={"/home/user/x.sh": "ls"}), True),
        (RunFiles(further={"/home/user/package.json": "{}"}), True),
    ],
    ids=["none", "no file", "not told", "script", "package"],
)
def test_the_judges_know_whether_they_are_shown_a_file(files, shown):
    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="bash_exec",
        args_of=lambda: {"command": "npm test"},
        user_messages=[],
        subject=None,
        effect=Effect.SHELL,
        files=files,
    )

    assert not failed and call is not None
    assert call.files_shown is shown


@pytest.mark.parametrize(
    "effect, outside",
    [
        (Effect.SHELL, False),
        (Effect.TEAM, False),
        (Effect.PLATFORM, False),
        (Effect.READ, False),
        (Effect.EXTERNAL_JUDGED, True),
        (Effect.EXTERNAL, True),
    ],
)
def test_the_judges_know_what_the_platform_declares_to_act_outside(effect, outside):
    """A workflow's effect is the worst of its blocks', and an MCP tool's is its
    server's word, so neither has to be a block."""
    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="run_agent",
        args_of=dict,
        user_messages=[],
        subject=Subject(key="workflow:g", name="Weekly report", effect=effect),
        effect=effect,
        files=None,
    )

    assert not failed and call is not None
    assert (call.declared_outside, call.block) == (outside, None)


@pytest.mark.parametrize(
    "told, effect, least, unread, outside",
    [
        (
            Told(kind="block", least="consequential"),
            Effect.EXTERNAL,
            "consequential",
            False,
            True,
        ),
        (
            Told(kind="block", least="own_recoverable"),
            Effect.EXTERNAL_JUDGED,
            "own_recoverable",
            False,
            True,
        ),
        (Told(kind="web_request"), Effect.EXTERNAL, "contained", False, True),
        # Part of it could not be read.
        (
            Told(kind="workflow", unread=True),
            Effect.EXTERNAL,
            "consequential",
            True,
            True,
        ),
        # A click that can send nothing.
        (Told(kind="browser", light=True), Effect.EXTERNAL, "contained", False, False),
        # Nobody could read any of it.
        (None, Effect.EXTERNAL, "consequential", False, True),
        (None, Effect.PLATFORM, "contained", False, False),
        (None, Effect.SHELL, "contained", False, False),
    ],
)
def test_the_judge_knows_what_there_is_to_tell_of_the_thing(
    mocker, told, effect, least, unread, outside
):
    mocker.patch(f"{_CALLS}.get_block_definition", return_value=None)

    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="run_capability",
        args_of=dict,
        user_messages=[],
        subject=Subject(key="block:b", name="x", effect=effect, told=told),
        effect=effect,
        files=None,
    )

    assert not failed and call is not None
    assert (call.least_tier, call.unread, call.declared_outside) == (
        least,
        unread,
        outside,
    )
    assert (call.told, call.told_kind) == (
        (told.facts, told.kind) if told else ((), None)
    )


def test_a_call_with_no_block_or_workflow_reaches_no_least():
    call, _ = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="post_to_chat_platform",
        args_of=dict,
        user_messages=[],
        subject=None,
        effect=Effect.EXTERNAL_JUDGED,
        files=None,
    )

    assert call is not None
    assert (call.least_tier, call.declared_outside) == ("contained", True)


async def test_only_a_package_is_recorded_as_one(capture, judges):
    # One that could not be read is kept by its bare name.
    texts = {"/home/user/lib.sh": "ls", "package.json": None}

    shadow_arms.launch(
        "user-1",
        Inputs(user_messages=[], arm_call=_CALL, files=RunFiles(texts=texts)),
        dict(_EVENT),
    )
    await _settled()

    events = _recorded(capture).values()
    assert [(e["files_n"], e["package_shown"]) for e in events] == [(2, False)] * 2


@pytest.mark.parametrize("arm", shadow_arms.ARMS.values(), ids=list(shadow_arms.ARMS))
def test_jev_and_two_tries_of_sonnet_fit_a_judges_deadline(arm):
    """Else a call that Sonnet never answers runs out of the shadow's time, which is
    recorded as an error and not as what the call would then get."""
    jev_s = ChatConfig.model_fields["gate_jev_timeout_s"].default

    assert jev_s + 2 * shadow_arms.LLM_TIMEOUT_S < arm.deadline_s - 1


async def test_the_shadow_hands_its_inputs_and_event_to_the_judges(mocker):
    mocker.patch.object(action_shadow.posthog_client, "capture")
    also = MagicMock()

    await action_shadow.judge_later(
        "user-1",
        _session([]),
        mode="auto",
        tool_name="bash_exec",
        tool_call_id="call-1",
        inputs=AsyncMock(return_value=_READ),
        judge=AsyncMock(return_value=action_shadow.unjudged(Effect.SHELL, None)),
        also=also,
    )
    await asyncio.wait_for(asyncio.gather(*action_shadow._in_flight), timeout=10)

    also.assert_called_once()
    read, event = also.call_args.args
    assert read is _READ
    assert (event["tool_name"], event["tool_call_id"], event["chat_session_id"]) == (
        "bash_exec",
        "call-1",
        "chat-1",
    )


@pytest.fixture
def shadowing(mocker):
    """``check_action`` in shadow mode, with the shadow's own judgement stubbed."""
    mocker.patch(f"{_GATE}.gate_mode", AsyncMock(return_value="shadow"))
    mocker.patch(f"{_GATE}.approved_on_card", AsyncMock(return_value=False))
    return mocker.patch(f"{_GATE}.action_shadow.judge_later", AsyncMock())


async def test_the_gate_hands_the_judges_the_call_and_its_id(shadowing, judges, mocker):
    snapshot = mocker.spy(shadow_arms, "snapshot")
    session = _session([ChatMessage(role="user", content="run the tests")])

    decision = await check_action(
        "bash_exec", {"command": "ls"}, "user-1", session, "call-7"
    )

    assert decision.allowed
    handed = shadowing.await_args.kwargs
    assert handed["tool_call_id"] == "call-7"
    assert (handed["also"].func, handed["also"].args) == (
        shadow_arms.launch,
        ("user-1",),
    )
    read = await handed["inputs"]()
    snapshot.assert_called_once_with(session, "bash_exec", "call-7")
    assert read.arm_call is not None


async def test_a_call_without_an_id_gets_its_own_stand_in(shadowing, judges, mocker):
    snapshot = mocker.spy(shadow_arms, "snapshot")
    session = _session([ChatMessage(role="user", content="run the tests")])

    for _ in range(2):
        await check_action("bash_exec", {"command": "ls"}, "user-1", session)
    first, second = (call.kwargs for call in shadowing.await_args_list)
    await first["inputs"]()

    assert first["tool_call_id"].startswith("sdk-")
    assert first["tool_call_id"] != second["tool_call_id"]
    snapshot.assert_called_once_with(session, "bash_exec", first["tool_call_id"])


async def test_a_judge_that_cannot_record_costs_the_other_judge_nothing(
    capture, judges
):
    capture.side_effect = [RuntimeError("posthog down"), None]

    shadow_arms.launch("user-1", None, dict(_EVENT))

    assert [call.args[2]["arm"] for call in capture.call_args_list] == [
        "tuned",
        "other",
    ]


def _raise(*args: Any) -> Any:
    raise RuntimeError("unreadable")


@pytest.mark.parametrize(
    "lookup, args_of",
    [(_raise, dict), (lambda key: None, _raise)],
    ids=["block", "args"],
)
def test_a_call_the_judges_cannot_read_is_their_failure_alone(mocker, lookup, args_of):
    mocker.patch(f"{_CALLS}.get_block_definition", side_effect=lookup)
    subject = Subject(key="block:abc", name="Send email", effect=Effect.EXTERNAL)

    assert shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="run_block",
        args_of=args_of,
        user_messages=[],
        subject=subject,
        effect=Effect.EXTERNAL,
        files=None,
    ) == (None, True)


async def test_a_block_lookup_that_fails_leaves_the_shadows_own_inputs_whole(
    judges, mocker
):
    mocker.patch(f"{_CALLS}.get_block_definition", side_effect=RuntimeError("down"))
    mocker.patch(f"{_GATE}.approved_on_card", AsyncMock(return_value=False))
    subject = Subject(key="block:abc", name="Send email", effect=Effect.EXTERNAL)
    session = _session([ChatMessage(role="user", content="send it")])

    read = await _shadow_inputs(
        "run_block",
        {"block_id": "abc"},
        "user-1",
        session,
        AsyncMock(return_value=subject),
        None,
        "call-1",
    )

    assert (read.user_messages, read.subject) == (["send it"], subject)
    assert (read.arm_call, read.arms_failed) == (None, True)


@pytest.mark.parametrize(
    "owner, setting, value",
    [
        (shadow_arms.config, "gate_tuned_llm_model", "anthropic/claude-sonnet-6"),
        (shadow_arms.config, "gate_jev_timeout_s", 9.0),
        (shadow_arms, "LLM_TIMEOUT_S", 99.0),
        (shadow_arms, "ROUTE_VERSION", 99),
        (shadow_arms, "JEV_SURE", 0.5),
        (shadow_arms, "VOUCHED_AT", 0.5),
        (shadow_arms, "VOUCHED_QUESTION", "Is it?"),
        (shadow_arms, "LLM_RUBRIC", "Judge."),
        (shadow_arms, "OUTWARD_RUBRIC", "Judge."),
    ],
    ids=[
        "llm",
        "jev_timeout",
        "llm_timeout",
        "route",
        "sure",
        "at",
        "question",
        "rubric",
        "outward_rubric",
    ],
)
def test_each_judge_has_its_own_version_and_its_settings_move_it(
    judges, mocker, owner, setting, value
):
    before = {name: shadow_arms.arm_version(name) for name in ("tuned", "other")}
    mocker.patch.object(owner, setting, value)
    shadow_arms.arm_version.cache_clear()
    after = {name: shadow_arms.arm_version(name) for name in ("tuned", "other")}

    assert before["tuned"] != before["other"]
    assert all(after[name] != before[name] for name in before)


def test_the_judges_read_the_arguments_as_proposed():
    proposed = {"graph": {"nodes": [{"id": "a"}]}}

    call, failed = shadow_arms.arm_call(
        Snapshot(rows=()),
        tool_name="create_agent",
        args_of=lambda: proposed,
        user_messages=[],
        subject=None,
        effect=Effect.PLATFORM,
        files=None,
    )
    # The tool rewrites its own arguments as it runs, before the judges read.
    proposed["graph"]["nodes"].append({"id": "b"})
    proposed["graph"]["version"] = 2

    assert not failed and call is not None
    assert call.args == {"graph": {"nodes": [{"id": "a"}]}}


def test_the_event_takes_only_codes_and_numbers_from_a_verdict():
    """A free-text field added to ``ArmVerdict`` would reach PostHog unnoticed:
    its fields go to the event whole."""
    # Words of the policy table and model names, never the user's.
    words = {"tier", "auth", "stage1_tier", "stage1_auth", "jev_model", "llm_model"}
    for name, field in ArmVerdict.model_fields.items():
        for kind in _kinds(field.annotation):
            assert (
                get_origin(kind) is Literal
                or kind in (int, float, bool)
                or (kind is str and name in words)
            ), name


def _kinds(annotation: Any) -> list[Any]:
    if get_origin(annotation) in (Union, UnionType):
        return [kind for kind in get_args(annotation) if kind is not type(None)]
    return [annotation]
