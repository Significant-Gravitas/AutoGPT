"""
Translation layer for autogpt-local-executor shim error codes.

The text here is read by the model, which repeats it to the user: it says
"AutoGPT on that computer" or "the computer", never the shim, the daemon or
the executor, which are this code's names for it and mean nothing to them. A
command is named only where running it is the remedy
(``local_pc_wording_test`` holds both).

The shim's wire `ERROR` envelope is structured:

    {
      "type": "ERROR",
      "id": "...",
      "ts": ...,
      "payload": {
        "code": "PATH_OUTSIDE_ALLOWED_ROOT",
        "message": "Path /etc/passwd is outside allowed root ...",
        "fatal": false,
        "details": {...}     # optional, shape varies per code
      }
    }

Those `code` values are opaque enums when surfaced to an LLM. This module
maps each code to an actionable English string that uses the shim's actual
HELLO metadata (allowed_root, platform, arch, ...) plus the per-code
`details` dict so the message tells the LLM *what to do next*, not just
*what went wrong*.

See `autogpt-local-executor/docs/PROTOCOL.md` (Error codes) and
`autogpt-local-executor/docs/COMPUTER_USE.md` (per-code `details`
examples) for the source of truth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from backend.copilot.local_pc_access import Capability, LocalPCAccess, off_sentence
from backend.copilot.local_pc_problems import not_working_sentence, not_working_tell

if TYPE_CHECKING:
    from .local_pc_shim import LocalPCShim


def _shim_allowed_root(shim: "LocalPCShim | None") -> str:
    return (
        shim.allowed_root
        if shim is not None and shim.allowed_root
        else "the workspace root"
    )


def _shim_platform(shim: "LocalPCShim | None") -> str:
    return shim.platform if shim is not None and shim.platform else "this OS"


def _shim_arch(shim: "LocalPCShim | None") -> str:
    return shim.arch if shim is not None and shim.arch else "unknown"


def _details_path(details: dict, message: str) -> str:
    """Pick the most useful path-ish value from the details dict."""
    for key in ("path", "requested_path", "dst", "src"):
        val = details.get(key)
        if val:
            return str(val)
    return message or "<unknown path>"


def _path_outside_allowed_root(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        f"The path you tried (`{_details_path(details, message)}`) is outside "
        f"the user's local workspace. Write inside `{_shim_allowed_root(shim)}` "
        "instead. AutoGPT on that computer reaches only the paths under that "
        "folder."
    )


def _path_reserved_name(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        "The path uses a Windows reserved name (CON, PRN, NUL, COM1-9, "
        "LPT1-9). Pick a different basename — these are blocked at the OS "
        "level on Windows even if the rest of the path is valid."
    )


def _path_invalid_chars(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        f"The path contains characters illegal on {_shim_platform(shim)} "
        '(e.g. `<`, `>`, `:`, `"`, `|`, `?`, `*` on Windows; null bytes '
        "anywhere). Sanitize the filename and retry."
    )


def _path_not_found(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    path = _details_path(details, message)
    return (
        f"Path `{path}` doesn't exist. Read the directory's listing first "
        "(FILE_LIST, or `ls`/`dir` in a shell) to find the right path."
    )


def _path_not_empty(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    path = _details_path(details, message)
    return (
        f"Directory `{path}` is not empty — pass `recursive=true` to delete "
        "it and its contents, or empty it first."
    )


def _path_exists(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    path = _details_path(details, message)
    return f"Destination `{path}` already exists — pass `overwrite=true` to replace it."


def _command_timeout(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    timeout = details.get("timeout_seconds")
    timeout_str = f"{timeout}s" if timeout is not None else "configured"
    tool = details.get("tool")
    if tool and details.get("started") is False:
        return (
            f"`{tool}` didn't start: the computer was busy with another call until "
            f"its {timeout_str} limit passed. Nothing ran; call it again."
        )
    if tool:
        return (
            f"`{tool}` didn't finish within its {timeout_str} limit, so the "
            "computer stopped cua-driver to end it. Anything it already did stays "
            "done: read the window's state before trying again."
        )
    return (
        f"The command exceeded its {timeout_str} timeout. Either increase the "
        "timeout or break the work into smaller commands. The computer killed "
        "the process; partial output may be in stdout/stderr."
    )


def _shell_not_available(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    requested = details.get("requested_shell") or details.get("shell") or "<unknown>"
    return (
        f"Shell `{requested}` isn't installed on {_shim_platform(shim)}. "
        'Try `shell: "auto"` to use the OS default, or use `argv: [...]` '
        "to skip shell entirely. Note bash isn't always present on Windows."
    )


def _permission_pending(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    permission = details.get("permission") or "Accessibility / Screen Recording"
    return (
        f"macOS {permission} permission is not granted (or was revoked). "
        "Ask the user to run `autogpt-shim doctor` on that computer, which "
        "requests it, or to enable it for CuaDriver in System Settings → "
        "Privacy & Security, then retry on the next turn."
    )


def _clipboard_concealed(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    reason = details.get("reason")
    if reason in ("writeback_only", "writeback_overwritten"):
        return (
            "On this computer `clipboard_read` returns only text you put on the "
            "clipboard with `clipboard_write` in the last 30 seconds"
            + (
                ", and something replaced it since"
                if reason == "writeback_overwritten"
                else ""
            )
            + ". Read the value from the app's window instead, or ask the user to "
            "paste it into the chat."
        )
    if reason == "changed":
        return "The clipboard changed while it was being read. Read it again."
    marker = details.get("marker")
    marker_str = f" ({marker})" if marker else ""
    return (
        f"A password manager marked the clipboard's contents private{marker_str}, "
        "so AutoGPT on that computer won't read them. Skip this read, or ask the "
        "user to paste the value if it's meant to be shared."
    )


def _feature_not_supported(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    tool = details.get("tool") or details.get("op") or details.get("feature")
    subject = f"`{tool}`" if tool else "That operation"
    reason = message or "not offered on this computer"
    return (
        f"{subject} isn't available on this computer ({_shim_platform(shim)}): "
        f"{reason}. Call `local_pc_computer_tools` to see the tools it offers."
    )


def _approval_required(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    tool = details.get("tool") or "that tool"
    argument = details.get("argument") or "an argument"
    return (
        f"`{tool}` with `{argument}` reaches the computer's disk, so it runs only "
        "after the user approves that call, and this one wasn't approved. Nothing "
        "ran. Don't reach the file another way."
    )


# What the computer calls each capability (``details.required_capability``),
# and the one of ours whose off-sentence says how the user turns it on.
_SWITCHED_CAPABILITIES: dict[str, Capability] = {
    "shell": "commands",
    "computer_use": "screen",
}
_OTHER_CAPABILITIES = {
    "files": "file access",
    "recording": "workflow recording",
    "local_llm": "local models",
    "directory_browse": "folder browsing",
}


def _capability_not_granted(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    """The computer refused a call because it does not offer what the call
    needs. The platform grants everything a computer offers, so "not granted"
    means the computer left it out of its hello: switched off there, or it
    could not start."""
    required = details.get("required_capability") or details.get("capability")
    switched = _SWITCHED_CAPABILITIES.get(str(required))
    if switched is not None:
        computer = LocalPCAccess(
            name=shim.display_name if shim is not None else "",
            platform=shim.platform if shim is not None else "",
        )
        problem = shim.computer_use_problem if shim is not None else ""
        if switched == "screen" and problem:
            # The computer said why: what it has not been allowed is not a
            # switch of AutoGPT's that is off.
            why = not_working_sentence(problem, computer.computer)
            return f"Nothing ran. {why} {not_working_tell(problem)}"
        return (
            f"Nothing ran. {off_sentence(switched, 'not_offered', computer)} "
            "Tell the user what is off and how it is turned on, as said here."
        )
    what = _OTHER_CAPABILITIES.get(str(required), "what this call needs")
    return (
        f"Nothing ran: AutoGPT on that computer is not offering {what} right "
        "now. Nothing in this chat turns it on. Tell the user it is not "
        "available on that computer, and skip it."
    )


def _shim_overloaded(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    max_concurrent = details.get("max_concurrent") or "the"
    return (
        f"The computer is at its concurrency cap ({max_concurrent} concurrent "
        "ops). Retry in a moment, or batch smaller ops to reduce concurrency."
    )


def _auth_failed(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    windows = shim is not None and shim.platform.lower() == "windows"
    sign_in = (
        "On the Windows app the user chooses AutoGPT's icon by the clock, then "
        '"Sign in…"; where AutoGPT was started from a command line instead, '
        "the user runs `autogpt-shim auth`."
        if windows
        else "The user runs `autogpt-shim auth` on that computer."
    )
    return (
        "AutoGPT on that computer is no longer signed in to the user's "
        f"account, so this chat can't use the computer until it is. {sign_in}"
    )


def _unsupported_arch(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        f"That computer runs on an architecture the platform doesn't "
        f"support (`{_shim_arch(shim)}`). x86_64 and arm64 are supported."
    )


def _write_unconfirmed(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        "The FILE_WRITE was sent but the connection dropped before the "
        "computer acknowledged. The file may or may not have been written. "
        "Verify with a FILE_STAT and re-write if needed."
    )


def _file_too_large(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    max_bytes = details.get("max_file_size_bytes")
    attempted = details.get("attempted_bytes")
    op = details.get("op") or "read/write"
    if max_bytes is not None:
        max_str = f"{max_bytes} bytes"
    else:
        max_str = "the computer's configured limit"
    attempted_str = f" (attempted {attempted} bytes)" if attempted is not None else ""
    return (
        f"File exceeded the computer's max size ({max_str}){attempted_str}. "
        f"Chunk the {op} by reading/writing smaller sections with "
        "offset+length, or compress on the user's side first."
    )


# Where the docs of AutoGPT's app for a computer say how to install it with
# pipx, and how to add computer use's driver to such an install. The package
# is on no package index, so a command that installs it by name can't work.
_PIPX_GUIDE = (
    "https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/"
    "README.md#with-pipx"
)
_COMPUTER_USE_GUIDE = (
    "https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/"
    "docs/COMPUTER_USE.md#turning-it-on"
)


def _dependency_missing(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    if details.get("dependency") == "cua-driver":
        return (
            "AutoGPT on that computer can't run cua-driver: "
            f"{message or 'not installed'}. "
            "What the user does depends on how they installed AutoGPT there. "
            "An install made with the command from AutoGPT's Local PC setup has "
            "cua-driver inside it, so one without it is damaged: they run that "
            "command again, which puts the install back in place. An install made "
            "with pipx has no cua-driver until they add it with `pipx inject`; "
            f"{_COMPUTER_USE_GUIDE} gives the command. Then ask them to run "
            "`autogpt-shim doctor`."
        )
    dep = details.get("dep")
    extra = details.get("extra")
    op = details.get("op")
    # What the setup command installs holds computer use and none of the
    # package's other extras, and has no environment to add packages to.
    with_pipx = (
        "The install that the command from AutoGPT's Local PC setup makes "
        "doesn't have it and can't have it added: the `hardware` and `local-llm` "
        "extras need AutoGPT on that computer installed with pipx, with the "
        f"extra's packages added to that install. {_PIPX_GUIDE} shows how."
    )
    if not dep:
        # Fallback: passthrough message — the shim's wording is usually
        # already specific (e.g. "Pillow is required for screenshots"). It
        # names no package, so nothing is said of extras or of pipx here:
        # a shim that can't run a program it holds reports this too, and
        # an extra doesn't help that.
        return (
            f"That computer is missing a runtime dependency for this op: "
            f"{message or '<no detail>'}. Ask the user to run "
            "`autogpt-shim doctor` on that computer, which says what is missing."
        )
    op_clause = f" for {op}" if op else ""
    extra_clause = f"the `{extra}` extra" if extra else "one of the extras"
    return (
        f"That computer needs the '{dep}' Python package installed{op_clause}. "
        f"It comes with {extra_clause} of AutoGPT's package for a computer. "
        f"{with_pipx}"
    )


def _recording_not_found(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    rec_id = details.get("recording_id") or "<unknown>"
    return (
        f"No recording with id `{rec_id}` exists on that computer. It may have "
        "been secure-erased after skill generation, or never started. Use "
        "`list_recordings` to see what's still buffered, or ask the user to "
        "start a new recording from the AutoGPT recording control."
    )


def _recording_channel_unavailable(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    channel = details.get("channel") or "<requested channel>"
    return (
        f"The `{channel}` capture channel isn't available on this machine "
        "(e.g. the browser companion extension isn't connected, or the "
        "desktop accessibility tree isn't exposed for the active app). The "
        "recording can still proceed on the screenshot+action floor — drop "
        f"`{channel}` from the channels list and retry. Steps in that app "
        "will degrade to visual replay, not fail."
    )


def _recording_already_active(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    rec_id = details.get("recording_id") or "<active recording>"
    return (
        f"A recording (`{rec_id}`) is already in progress on this machine. "
        "Only one recording can be active at a time. Ask the user to stop it "
        "from the AutoGPT recording control before starting another."
    )


def _consent_required(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        "Recording can't start without a consent token AutoGPT on that "
        "computer issues after the user confirms in an OS-native dialog it "
        "shows there. The platform cannot self-assert this consent. Ask the "
        "user to confirm recording in that dialog; the computer then supplies "
        "the token for START_RECORDING."
    )


def _interpretation_unavailable(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    route = details.get("interpretation_route") or details.get("route") or "<route>"
    return (
        f"The interpretation route `{route}` needs a local model this "
        "machine doesn't have (no local extractor / OCR / vision model), and "
        "the user declined the cloud fallback. Either ask the user to "
        "install a local model and re-record, or — if they consent — retry "
        "with the `screenshots_to_cloud` route behind that computer's "
        "consent gate."
    )


def _internal_error(
    code: str, message: str, details: dict, shim: "LocalPCShim | None"
) -> str:
    return (
        "AutoGPT on that computer hit an unexpected internal error: "
        f"`{message or '<no message>'}`. "
        "Try again; if it persists, ask the user to inspect the local audit log "
        "with `autogpt-shim audit tail`."
    )


_Translator = Callable[[str, str, dict, "LocalPCShim | None"], str]


_TRANSLATIONS: dict[str, _Translator] = {
    "PATH_OUTSIDE_ALLOWED_ROOT": _path_outside_allowed_root,
    "PATH_RESERVED_NAME": _path_reserved_name,
    "PATH_INVALID_CHARS": _path_invalid_chars,
    "PATH_NOT_FOUND": _path_not_found,
    "PATH_NOT_EMPTY": _path_not_empty,
    "PATH_EXISTS": _path_exists,
    "COMMAND_TIMEOUT": _command_timeout,
    "SHELL_NOT_AVAILABLE": _shell_not_available,
    "PERMISSION_PENDING": _permission_pending,
    "CLIPBOARD_CONCEALED": _clipboard_concealed,
    "FEATURE_NOT_SUPPORTED": _feature_not_supported,
    "APPROVAL_REQUIRED": _approval_required,
    "CAPABILITY_NOT_GRANTED": _capability_not_granted,
    "SHIM_OVERLOADED": _shim_overloaded,
    "AUTH_FAILED": _auth_failed,
    "UNSUPPORTED_ARCH": _unsupported_arch,
    "WRITE_UNCONFIRMED": _write_unconfirmed,
    "FILE_TOO_LARGE": _file_too_large,
    "DEPENDENCY_MISSING": _dependency_missing,
    "RECORDING_NOT_FOUND": _recording_not_found,
    "RECORDING_CHANNEL_UNAVAILABLE": _recording_channel_unavailable,
    "RECORDING_ALREADY_ACTIVE": _recording_already_active,
    "CONSENT_REQUIRED": _consent_required,
    "INTERPRETATION_UNAVAILABLE": _interpretation_unavailable,
    "INTERNAL_ERROR": _internal_error,
}


def translate_shim_error(
    code: str,
    message: str,
    details: dict | None,
    shim: "LocalPCShim | None",
) -> str:
    """
    Convert a shim wire ERROR envelope into an LLM-friendly recovery hint.

    Never raises — unknown codes fall through to a passthrough string so
    the LLM at least sees the raw enum and the shim-supplied message.
    """
    safe_details: dict = details if isinstance(details, dict) else {}
    safe_message: str = message or ""
    safe_code: str = code or "INTERNAL_ERROR"
    translator = _TRANSLATIONS.get(safe_code)
    if translator is None:
        return f"The computer reported {safe_code}: {safe_message}"
    try:
        return translator(safe_code, safe_message, safe_details, shim)
    except Exception as exc:
        # Defensive: a malformed details shape should never escape as an
        # uncaught exception — it would just be replaced with another
        # opaque error string in the upstream handler.
        return (
            f"The computer reported {safe_code}: {safe_message} "
            f"(translator fallback: {exc})"
        )
