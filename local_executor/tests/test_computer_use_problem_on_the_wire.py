"""Why computer use is not working, as the platform is told it: in HELLO,
and in STATUS for as long as the connection lasts.

A person's Mac had computer use turned on and macOS had not allowed it yet.
This computer said so, in its menu and in `status`. The platform was told
only that computer use was not offered, so a chat's model, asked what was on
the screen, could tell the person nothing of what to allow: it guessed
"Terminal or similar". The word this computer has for the reason
(local_state.NO_COMPUTER_USE) goes to the platform with what it offers.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from autogpt_local_executor import local_state, platform_info
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import ShimDaemon, _LeftOut
from autogpt_local_executor.local_state import DaemonState
from autogpt_local_executor.protocol import (
    Arch,
    HelloPayload,
    Platform,
    StatusPayload,
    dump_message,
    wire_problem,
)
from tests.cua_fakes import FAKE, fake_bridge, fake_log

__all__ = ["fake_log"]  # a fixture, used by name

ROOT = Path(__file__).resolve().parents[1]
# Where the platform has its sentence for each word (the model reads it).
PLATFORM_SENTENCES = (
    ROOT.parent / "autogpt_platform" / "backend" / "backend" / "copilot" / "local_pc_problems.py"
)

_GRANTS = [
    ({"accessibility": False, "screen_recording": True}, "accessibility"),
    ({"accessibility": True, "screen_recording": False}, "screen_recording"),
    ({}, "accessibility+screen_recording"),
]


def _config(tmp_path: Path, **overrides) -> ShimConfig:
    return ShimConfig(
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "_audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
        **overrides,
    )


def _daemon(config: ShimConfig) -> ShimDaemon:
    audit = AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32)
    daemon = ShimDaemon(config=config, token_store=MagicMock(), audit=audit)
    daemon._computer_handler._driver = fake_bridge(
        platform="darwin", binary=config.cua_driver_path or FAKE
    )
    return daemon


def _with_driver(tmp_path: Path, **overrides) -> ShimConfig:
    return _config(tmp_path, enable_computer_use=True, cua_driver_path=str(FAKE), **overrides)


def _hello(**fields) -> HelloPayload:
    return HelloPayload(
        shim_version="0.14.0",
        machine_id="machine-1",
        platform=Platform.DARWIN,
        arch=Arch.ARM64,
        capabilities=["shell", "files"],
        allowed_root="/Users/nick/work",
        **fields,
    )


# ── The word ─────────────────────────────────────────────────────────────────


def test_every_word_this_computer_has_for_it_goes_on_the_wire_as_it_is() -> None:
    """The words are the state's, which `status` and the tray read."""
    for word in local_state.NO_COMPUTER_USE:
        assert wire_problem(word) == word
        assert _hello(computer_use_problem=word).computer_use_problem == word


@pytest.mark.parametrize(
    "word",
    [None, "", "Accessibility", "accessibility and screen recording", "_missing", "a" * 65],
)
def test_what_the_wire_has_no_shape_for_is_no_word(word: str | None) -> None:
    assert wire_problem(word) is None


def test_a_payload_refuses_what_is_not_a_word_so_the_word_is_always_handed_through() -> None:
    """Which is why HELLO and STATUS take theirs through wire_problem: a
    frame that can't be built is a computer that does not connect."""
    with pytest.raises(ValidationError):
        _hello(computer_use_problem="Not A Word")
    with pytest.raises(ValidationError):
        StatusPayload(in_flight=0, max_concurrent=4, computer_use_problem="Not A Word")


def test_a_hello_and_a_status_say_none_unless_told() -> None:
    assert _hello().computer_use_problem is None
    assert StatusPayload(in_flight=0, max_concurrent=4).computer_use_problem is None


# ── HELLO ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("grants", "word"), _GRANTS)
async def test_a_hello_says_which_macos_permission_keeps_computer_use_out(
    tmp_path, monkeypatch, fake_log, grants: dict, word: str
) -> None:
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps(grants))
    daemon = _daemon(_with_driver(tmp_path))
    try:
        await daemon._preflight_or_raise()
        hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert hello.payload.computer_use_problem == word
    # It connects all the same, for files and for commands.
    assert "computer_use" not in hello.payload.capabilities
    assert {"files", "shell"} <= set(hello.payload.capabilities)
    assert json.loads(dump_message(hello))["payload"]["computer_use_problem"] == word


async def test_a_hello_says_a_part_is_missing_where_there_is_no_driver(tmp_path) -> None:
    config = _config(tmp_path, enable_computer_use=True, cua_driver_path=str(tmp_path / "x"))
    daemon = _daemon(config)

    await daemon._preflight_or_raise()
    hello = await daemon._build_hello()

    assert hello.payload.computer_use_problem == "missing"
    assert "computer_use" not in hello.payload.capabilities


async def test_a_hello_that_offers_computer_use_gives_no_reason(
    tmp_path, monkeypatch, fake_log
) -> None:
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    daemon = _daemon(_with_driver(tmp_path))
    try:
        await daemon._preflight_or_raise()
        hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert "computer_use" in hello.payload.capabilities
    assert hello.payload.computer_use_problem is None
    assert json.loads(dump_message(hello))["payload"]["computer_use_problem"] is None


async def test_a_hello_gives_no_reason_where_a_person_turned_computer_use_off(tmp_path) -> None:
    """Off is a person's choice, not something that is not working: the
    platform tells a chat where the switch is."""
    daemon = _daemon(_config(tmp_path, enable_computer_use=False))
    # What an earlier run of this computer, with computer use on, left said.
    daemon._computer_use_problem = "accessibility"

    hello = await daemon._build_hello()

    assert "computer_use" not in hello.payload.capabilities
    assert hello.payload.computer_use_problem is None


async def test_a_reason_the_wire_cannot_carry_never_keeps_a_hello_from_being_built(
    tmp_path, monkeypatch
) -> None:
    """A word added to the state some day in another shape must cost the
    platform the reason and nothing else: files and commands connect."""
    daemon = _daemon(_with_driver(tmp_path))

    async def left_out(_by: float) -> _LeftOut:
        return _LeftOut("A Reason In Words", "as the log has it")

    monkeypatch.setattr(daemon, "_computer_use_for_hello", left_out)

    hello = await daemon._build_hello()

    assert hello.payload.computer_use_problem is None
    assert {"files", "shell"} <= set(hello.payload.capabilities)
    assert "computer_use" not in hello.payload.capabilities


# ── STATUS ───────────────────────────────────────────────────────────────────


def test_a_status_says_the_reason_as_it_stands_and_follows_it(tmp_path) -> None:
    """HELLO is said once and a connection lasts for days: a part that was
    still starting turns out to be missing, with no new HELLO."""
    daemon = _daemon(_with_driver(tmp_path))

    daemon._computer_use_works("not_starting", "cua-driver is still starting")
    starting = daemon._build_status_message()
    daemon._computer_use_works("missing", "cua-driver is not installed")
    missing = daemon._build_status_message()
    daemon._computer_use_works()
    works = daemon._build_status_message()

    assert starting.payload.computer_use_problem == "not_starting"
    assert missing.payload.computer_use_problem == "missing"
    assert works.payload.computer_use_problem is None
    assert json.loads(dump_message(missing))["payload"]["computer_use_problem"] == "missing"


def test_a_chats_status_says_what_the_machines_state_was_last_told(tmp_path) -> None:
    """The driver, the desktop and the permissions are the computer's, and
    every chat's check tells the machine's state: another chat's later
    check is the newest, and this chat's own word is from its start."""
    said = DaemonState(tmp_path / "state")
    child = _daemon(_with_driver(tmp_path, session_id="chat-1"))
    child._chat_work = said
    child._computer_use_works("accessibility+screen_recording", "neither is granted")

    said.computer_use_works("accessibility")

    assert child._computer_use_problem == "accessibility+screen_recording"
    assert child._build_status_message().payload.computer_use_problem == "accessibility"


def test_a_status_gives_no_reason_where_computer_use_is_turned_off(tmp_path) -> None:
    said = DaemonState(tmp_path / "state")
    said.computer_use_works("accessibility")
    daemon = _daemon(_config(tmp_path, enable_computer_use=False))
    daemon._local_state = said

    assert daemon._build_status_message().payload.computer_use_problem is None


def test_a_reason_the_wire_cannot_carry_never_keeps_a_status_from_being_built(tmp_path) -> None:
    """STATUS is how the platform learns this computer has a free slot."""
    daemon = _daemon(_with_driver(tmp_path))
    daemon._computer_use_problem = "A Reason In Words"
    daemon._in_flight = 1

    status = daemon._build_status_message()

    assert status.payload.computer_use_problem is None
    assert status.payload.in_flight == 1
    assert status.pending_capacity == daemon.config.max_concurrent - 1


def _worded_on_the_platform() -> set[str]:
    """The words the platform's module has a sentence for: the keys of its
    two tables, read from its source (it is another package's)."""
    tree = ast.parse(PLATFORM_SENTENCES.read_text(encoding="utf-8"))
    worded: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if names & {"_MACOS_SWITCHES", "_NOT_WORKING"}:
            worded |= {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    return worded


def test_the_platform_has_a_sentence_for_every_word_this_computer_can_give() -> None:
    """A word with none is answered there with "turned on and not
    working" and no more: a new word here needs its sentence there, in the
    same pull request, as PROTOCOL.md needs its row."""
    worded = _worded_on_the_platform()

    assert worded, "the platform's tables were not found where this test reads them"
    assert set(local_state.NO_COMPUTER_USE) <= worded


def test_the_document_says_what_the_field_is_and_what_an_older_side_does() -> None:
    document = (ROOT / "docs" / "PROTOCOL.md").read_text(encoding="utf-8")

    assert '"computer_use_problem": null' in document
    for word in local_state.NO_COMPUTER_USE:
        assert f"`{word}`" in document, word
    assert "A shim from before this field sends\nnone" in document
