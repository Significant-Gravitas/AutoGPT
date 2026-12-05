"""Nothing a tool of a connected computer says names this code's parts
(SECRT-3953).

"The shim", "the daemon" and "the Local PC executor" are what the backend
calls the AutoGPT app running on a user's computer. Otto repeats what it
reads, so a user was told to restart a daemon they had never heard of. A
tool's description, result and error say "AutoGPT on that computer" or "the
computer" instead. The chat's instructions are not in scope here: they are
what ``dev`` has.

Two checks, because each misses what the other finds: every string constant
in the modules that word this text, and the text those modules produce.

The same text has one name for seeing the screen and working the mouse and
keyboard: "computer use", the name of its switch on the computer. A second
name for it ("screen control") reads to a person as a second thing, and a
search for one name would miss text written in the other.
"""

import ast
import itertools
import re
from pathlib import Path
from unittest.mock import patch

import pytest

import backend.copilot as copilot
from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.sources.local_pc import local_pc_entries
from backend.copilot.local_pc_access import (
    CLOUD_DESKTOP_TOOLS,
    LOCAL_PC_COMPUTER_TOOL,
    SCREEN_TOOLS,
    LocalPCAccess,
    called_by_name,
    off_refusal,
    search_note,
    tool_refusal,
)
from backend.copilot.sdk.computer_use_tools import LOCAL_PC_COMPUTER_TOOLS
from backend.copilot.tools.bash_exec import BashExecTool
from backend.copilot.tools.local_pc_errors import _TRANSLATIONS, translate_shim_error
from backend.copilot.tools.local_pc_shim import LocalPCShim

_INTERNAL_WORD = re.compile(r"shim|daemon|executor", re.IGNORECASE)
# A command stays where running it is the remedy, and a link is what it is.
_COMMAND = re.compile(r"`autogpt-shim (?:auth|doctor|audit tail)`")
_LINK = re.compile(r"https://\S+")

_COPILOT = Path(copilot.__file__).parent
# The modules whose strings the model reads in a Local PC chat.
_MODULES = (
    "local_pc_access.py",
    "capabilities/sources/local_pc.py",
    "sdk/computer_use_tools.py",
    "sdk/computer_use_results.py",
    "tools/local_pc_errors.py",
    "tools/local_pc_shim.py",
)
# Strings in those modules that are not prose for the model: the wire's own
# names, a metric label, a close reason sent to the computer, messages for a
# programmer, and a forward reference in a type alias.
_NOT_FOR_THE_MODEL = frozenset(
    {
        "LocalPCShim | None",
        "SHIM_OVERLOADED",
        "shim_version",
        "shim_version contains unsupported characters",
        "another_shim_connected",
        "Another shim connected for this session",
        "LocalPCShim.commands.run: either command or argv must be set",
    }
)


def _internal_words(text: str) -> list[str]:
    return _INTERNAL_WORD.findall(_LINK.sub("", _COMMAND.sub("", text)))


def _prose_strings(path: Path) -> list[tuple[int, str]]:
    """Every string constant in *path* outside docstrings, type annotations
    and log calls, none of which reach the model."""
    tree = ast.parse(path.read_text())
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skipped.add(id(first.value))
        annotations: list[ast.expr | None] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations.append(node.returns)
        if isinstance(node, ast.arg):
            annotations.append(node.annotation)
        if isinstance(node, ast.AnnAssign):
            annotations.append(node.annotation)
        is_log = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "logger"
        )
        for root in [*annotations, *([node] if is_log else [])]:
            if root is not None:
                skipped.update(id(sub) for sub in ast.walk(root))
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skipped
        and node.value not in _NOT_FOR_THE_MODEL
    ]


@pytest.mark.parametrize("module", _MODULES)
def test_no_string_in_a_wording_module_names_this_codes_parts(module: str):
    offenders = [
        f"{module}:{line}: {text!r}"
        for line, text in _prose_strings(_COPILOT / module)
        if _internal_words(text)
    ]
    assert not offenders, "\n".join(offenders)


def test_the_scan_reads_strings_and_skips_what_the_model_never_sees(tmp_path: Path):
    """The check above passes on an empty list, so it has to be able to fail."""
    source = tmp_path / "sample.py"
    source.write_text(
        '"""A docstring about the shim."""\n'
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        'def run(shim: "LocalPCShim | None") -> "ShimHello":\n'
        '    logger.info("the daemon said %s", shim)\n'
        '    name = "host"\n'
        '    return f"Restart the daemon on {name}"\n'
    )
    found = [text for _, text in _prose_strings(source)]
    assert "Restart the daemon on " in found
    assert "host" in found
    assert not any("docstring" in text or "said" in text for text in found)
    assert not any("Shim" in text for text in found)
    assert _internal_words("Restart the daemon on host") == ["daemon"]


def _shim(platform: str) -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.display_name = "OFFICE-PC"
    shim.platform = platform
    shim.arch = "x86_64"
    shim.allowed_root = "/work"
    return shim


# Details that take each translator down its other branches.
_DETAILS: tuple[dict, ...] = (
    {},
    {"tool": "click", "started": False, "timeout_seconds": 5},
    {"tool": "click", "timeout_seconds": 5},
    {"reason": "writeback_only"},
    {"reason": "changed"},
    {"required_capability": "shell"},
    {"required_capability": "computer_use"},
    {"required_capability": "files"},
    {"dependency": "cua-driver"},
    {"dep": "pyserial", "extra": "hardware", "op": "serial"},
    {"max_file_size_bytes": 10, "attempted_bytes": 20, "op": "read"},
)


def _produced_texts() -> list[str]:
    states = [
        LocalPCAccess(
            name=name, platform=platform, commands=commands, screen_off=screen_off
        )
        for name, platform, commands, screen_off in itertools.product(
            ("OFFICE-PC", ""),
            ("windows", "darwin", "linux", "wsl2"),
            (True, False),
            (None, "not_rolled_out", "not_offered", "not_approved", "declined"),
        )
    ]
    texts: list[str] = []
    for access in states:
        texts.append(off_refusal("bash_exec", "commands", "not_offered", access))
        texts += [
            off_refusal(name, "screen", reason, access)
            for name in SCREEN_TOOLS
            for reason in ("not_rolled_out", "not_offered", "not_approved", "declined")
        ]
        # With every tool, and without each one a permission can take that a
        # sentence would otherwise name (a file tool by the SDK's name).
        taken_one_at_a_time = (*SCREEN_TOOLS, "bash_exec", "Glob", "Read")
        for took in (frozenset(), *(frozenset({name}) for name in taken_one_at_a_time)):
            hidden = access.hidden_tools() | took
            texts += [
                tool_refusal(name, access, hidden) or ""
                for name in access.hidden_tools()
            ]
            texts.append(search_note(CLOUD_DESKTOP_TOOLS, True, access, hidden))
    for tools in (SCREEN_TOOLS, *(frozenset({name}) for name in SCREEN_TOOLS)):
        texts += [called_by_name(name, tools) for name in tools]
    for platform in ("windows", "linux"):
        shim = _shim(platform)
        texts += [
            translate_shim_error(code, "the raw message", details, shim)
            for code in [*_TRANSLATIONS, "A_CODE_NOBODY_KNOWS"]
            for details in _DETAILS
        ]
        # A tool's description is part of what the model is given.
        with patch(
            "backend.copilot.tools.bash_exec.get_current_sandbox", return_value=shim
        ):
            texts.append(BashExecTool().description)
    texts += [description for _, description, _, _ in LOCAL_PC_COMPUTER_TOOLS]
    for tools in (SCREEN_TOOLS, frozenset({LOCAL_PC_COMPUTER_TOOL})):
        for entry in local_pc_entries(CapabilityIndex([]), None, screen_tools=tools):
            texts += [entry.purpose, entry.description, " ".join(entry.tags)]
    return texts


def test_no_text_the_model_is_given_names_this_codes_parts():
    texts = _produced_texts()
    assert len(texts) > 500
    assert any("on the user's Local PC" in text for text in texts)
    offenders = [text for text in texts if _internal_words(text)]
    assert not offenders, "\n\n".join(offenders[:5])


_OTHER_NAME = re.compile(
    r"screen[ -]control|control(?:s|ling)? (?:of )?the screen", re.I
)


def test_the_capability_has_one_name_in_every_text_the_model_is_given():
    """ "Computer use", as its switch on the computer is named."""
    texts = _produced_texts()
    assert sum("omputer use" in text for text in texts) > 500
    offenders = [text for text in texts if _OTHER_NAME.search(text)]
    assert not offenders, "\n\n".join(offenders[:5])


@pytest.mark.parametrize("module", _MODULES)
def test_no_string_in_a_wording_module_has_another_name_for_it(module: str):
    offenders = [
        f"{module}:{line}: {text!r}"
        for line, text in _prose_strings(_COPILOT / module)
        if _OTHER_NAME.search(text)
    ]
    assert not offenders, "\n".join(offenders)


def test_a_command_is_named_only_where_running_it_is_the_remedy():
    """`autogpt-shim auth` used to be the remedy for a capability that was
    switched off, which it does not turn on."""
    shim = _shim("linux")
    naming = {
        code
        for code in _TRANSLATIONS
        for details in _DETAILS
        if "autogpt-shim" in translate_shim_error(code, "", details, shim)
    }
    assert naming == {
        "PERMISSION_PENDING",
        "AUTH_FAILED",
        "DEPENDENCY_MISSING",
        "INTERNAL_ERROR",
    }
    for text in _produced_texts():
        assert "autogpt-shim" not in _COMMAND.sub("", text)
        assert "<requested capability>" not in text
