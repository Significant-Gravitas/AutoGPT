"""What Otto last saw of a computer in a chat: what each look at a window named its
elements, which windows are open, and the newest screenshot.

The driver names an element only by a token from one look at one window ("s1:4"). What the
token stood for is kept here, as ``gate/seen_page`` keeps a browser's refs, so that the
judge and a card can be told what a click lands on. It is read only from the driver's own
list of elements, never from its tree's text, whose labels the window writes. So Otto's
look at a window asks for the list too (``with_list``), and Otto is handed the tree alone
(``as_asked``). A look that comes back without the list names nothing.
"""

import asyncio
import base64
import binascii
import contextlib
import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.blocks.typesafe._images import JevImage, jev_image
from backend.copilot.gate.seen_page import Control
from backend.copilot.gate.told import clipped
from backend.copilot.sdk.computer_use_approval import Place, use_key
from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

_SEEN, _SCREEN = "copilot:gate:seen-computer:", "copilot:gate:seen-screen:"
# As long as a browser's page is kept: far longer than the driver's tokens hold.
_SECONDS = 60 * 60
# A click can name an element of an earlier look, as of another window.
_MOST_LOOKS = 4
_MOST_ELEMENTS = 1_000
_MOST_WINDOWS = 64
_LABEL_CHARS = 200
# A run of a script calls the driver where nobody sees: its answer can hold the tokens
# of looks that were never kept.
_LOOKS_UNSEEN = frozenset({"run_script"})
_LOOK_TOOL = "get_window_state"
# The driver's tree format that sends its list of elements beside the tree Otto reads.
_BOTH = "both"
_ROLE = re.compile(r"[A-Za-z][A-Za-z ]{0,39}")
# What the driver writes in the label of an element scrolled out of view, in place of
# a name where it has none.
_REMARK = re.compile(
    r"off-screen: scroll it into view before a pixel action; element actions still "
    r"reach it\.?"
)


class Window(BaseModel):
    model_config = ConfigDict(frozen=True)

    app: str = ""
    title: str = ""
    pid: int | None = None


class Look(BaseModel):
    """One look at a window, and what it named each element."""

    model_config = ConfigDict(frozen=True)

    snapshot: str
    window_id: int | None = None
    pid: int | None = None
    # By the token a call names the element with.
    elements: dict[str, Control] = {}


class Seen(BaseModel):
    model_config = ConfigDict(frozen=True)

    # The newest first.
    looks: tuple[Look, ...] = ()
    # By window id, as text: the keys of JSON are.
    windows: dict[str, Window] = {}
    # The window that the newest screenshot shows, where the call named one.
    screenshot_of: int | None = None
    # Kept under a key of its own.
    screenshot: JevImage | None = Field(default=None, exclude=True, repr=False)

    def element(self, token: str) -> tuple[Look, Control] | None:
        for look in self.looks:
            if token in look.elements:
                return look, look.elements[token]
        return None

    def window(self, window_id: int | None) -> Window | None:
        return None if window_id is None else self.windows.get(str(window_id))

    def app_of(self, pid: int | None) -> str:
        apps = (window.app for window in self.windows.values() if window.pid == pid)
        return next((app for app in apps if app), "") if pid is not None else ""


def seen_key(session_id: str, place: Place) -> str:
    """One chat's, on one computer."""
    return f"{session_id}@{use_key(place)}"


def with_list(
    spec: dict[str, Any] | None, tool: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """*arguments*, asking for the driver's list of elements as well where Otto looks at a
    window without it and the driver can send both. A look at what changed since an
    earlier one can't carry the list, and a full one brings it anyway."""
    if tool != _LOOK_TOOL or "since" in arguments or arguments.get("full_output"):
        return arguments
    if arguments.get("tree_format", "markdown") != "markdown":
        return arguments
    if _BOTH not in _choices(spec, "tree_format"):
        return arguments
    return {**arguments, "tree_format": _BOTH}


def as_asked(
    result: dict[str, Any], asked: dict[str, Any], sent: dict[str, Any]
) -> dict[str, Any]:
    """The driver's answer as it gives it to the look Otto asked for: without the list
    that only ``with_list`` asked for, which would be about three times the tree's
    length, and with the line on how to write a token, which only that look's text has.
    """
    if sent.get("tree_format") == asked.get("tree_format"):
        return result
    structured = result.get("structured_content")
    if not isinstance(structured, dict):
        return result
    shown = {key: value for key, value in structured.items() if key != "elements"}
    if "tree_format" in shown:
        shown["tree_format"] = asked.get("tree_format", "markdown")
    content = result.get("content")
    hint = _token_line(structured)
    if hint is not None and isinstance(content, list) and content:
        content = [
            _with_hint(content[0], hint, structured["snapshot_id"]),
            *content[1:],
        ]
    return {**result, "content": content, "structured_content": shown}


def _token_line(structured: dict[str, Any]) -> str | None:
    """The driver's second line of a look's text, in its words; None where its tree is
    empty, as the driver leaves it out then."""
    snapshot = structured.get("snapshot_id")
    listed = structured.get("elements")
    tree = structured.get("tree_markdown")
    if not isinstance(snapshot, str) or not isinstance(listed, list):
        return None
    if not isinstance(tree, str) or not tree.strip():
        return None
    numbers = sorted(
        {
            number
            for each in listed
            if isinstance(each, dict)
            and (number := whole(each.get("element_index"))) is not None
        }
    )
    if not numbers:
        return None
    row = min((number for number in numbers if number > 0), default=0)
    line = (
        f"element_token for row [N] = {snapshot}:N "
        f'(row [{row}] is "{snapshot}:{row}")'
    )
    if structured.get("truncated"):
        line += (
            f"; this read stops at row [{numbers[-1]}], so rows past it from a larger "
            f"read are not in {snapshot}"
        )
    return line


def _with_hint(block: Any, hint: str, snapshot: str) -> Any:
    """*block* with *hint* under its first line, where that line is the driver's header
    for this look."""
    if not isinstance(block, dict) or block.get("type") != "text":
        return block
    text = block.get("text")
    if not isinstance(text, str) or hint in text:
        return block
    first, broken, rest = text.partition("\n")
    if not broken or f"snapshot_id={snapshot}" not in first:
        return block
    return {**block, "text": f"{first}\n{hint}\n{rest}"}


def _choices(spec: dict[str, Any] | None, argument: str) -> list[Any]:
    """The values the tool's input schema lists for *argument*."""
    schema = spec.get("input_schema") if isinstance(spec, dict) else None
    properties = schema.get("properties") if isinstance(schema, dict) else None
    field = properties.get(argument) if isinstance(properties, dict) else None
    choices = field.get("enum") if isinstance(field, dict) else None
    return choices if isinstance(choices, list) else []


async def last(key: str) -> Seen | None:
    """None where it can't be read: then nothing on the computer has a name."""
    seen = await _read(key)
    if seen is None:
        return None
    try:
        shot = await (await get_redis_async()).get(_SCREEN + key)
        screenshot = JevImage.model_validate_json(shot) if shot else None
    except Exception:
        logger.warning(f"Could not read the screenshot of {key}", exc_info=True)
        screenshot = None
    return seen.model_copy(update={"screenshot": screenshot})


async def remember(
    key: str, tool: str, arguments: dict[str, Any], result: dict[str, Any]
) -> None:
    """What the driver's answer to one call shows, kept for the calls after it. Never
    raises, as the call has run: what isn't kept is a name nobody knows."""
    try:
        await _remember(key, tool, arguments, result)
    except Exception:
        logger.warning(f"Could not keep what {tool} showed on {key}", exc_info=True)
        await _forget(key)


async def _remember(
    key: str, tool: str, arguments: dict[str, Any], result: dict[str, Any]
) -> None:
    if result.get("is_error"):
        return
    structured = result.get("structured_content")
    structured = structured if isinstance(structured, dict) else {}
    look = _look_of(structured, arguments)
    windows = _windows_of(structured)
    picture = _picture_of(result)
    if look is None and not windows and picture is None and tool not in _LOOKS_UNSEEN:
        return
    before = await _read(key) or Seen()
    seen = Seen(
        looks=() if tool in _LOOKS_UNSEEN else _newest(look, before.looks),
        windows=_merged(before.windows, windows),
        screenshot_of=(
            _window_id(arguments) if picture is not None else before.screenshot_of
        ),
    )
    if picture is None:
        await _keep(key, seen)
        return
    await _keep(key, seen, await asyncio.to_thread(jev_image, picture), shot=True)


async def _read(key: str) -> Seen | None:
    """Without the screenshot, which is kept apart."""
    try:
        kept = await (await get_redis_async()).get(_SEEN + key)
        return Seen.model_validate_json(kept) if kept else None
    except ValidationError:
        # Kept by another version of this.
        return None
    except Exception:
        logger.warning(f"Could not read what was seen on {key}", exc_info=True)
        return None


async def _keep(
    key: str, seen: Seen, screenshot: JevImage | None = None, *, shot: bool = False
) -> None:
    """``shot``: the call took a picture, which takes the place of the one before,
    ``screenshot`` being None where it can't be used."""
    try:
        redis = await get_redis_async()
        await redis.setex(_SEEN + key, _SECONDS, seen.model_dump_json())
        if not shot:
            return
        if screenshot is None:
            await redis.delete(_SCREEN + key)
        else:
            await redis.setex(_SCREEN + key, _SECONDS, screenshot.model_dump_json())
    except Exception:
        logger.warning(f"Could not keep what was seen on {key}", exc_info=True)
        # What was kept before would lend its names to this look's tokens.
        await _forget(key)


async def _forget(key: str) -> None:
    with contextlib.suppress(Exception):
        await (await get_redis_async()).delete(_SEEN + key, _SCREEN + key)


def _newest(look: Look | None, looks: tuple[Look, ...]) -> tuple[Look, ...]:
    if look is None:
        return looks
    others = [each for each in looks if each.snapshot != look.snapshot]
    return (look, *others)[:_MOST_LOOKS]


def _merged(windows: dict[str, Window], listed: dict[str, Window]) -> dict[str, Window]:
    """The windows listed last are the last to go."""
    older = {
        window_id: each
        for window_id, each in windows.items()
        if window_id not in listed
    }
    return dict(list({**older, **listed}.items())[-_MOST_WINDOWS:])


def _look_of(structured: dict[str, Any], arguments: dict[str, Any]) -> Look | None:
    """None without the driver's list: the tree's text isn't read (see the module)."""
    snapshot = structured.get("snapshot_id")
    listed = structured.get("elements")
    if not isinstance(snapshot, str) or not snapshot or not isinstance(listed, list):
        return None
    elements = _listed_elements(listed, snapshot)
    return Look(
        snapshot=snapshot,
        window_id=_window_id(arguments),
        pid=whole(arguments.get("pid")),
        elements=dict(list(elements.items())[:_MOST_ELEMENTS]),
    )


def _listed_elements(listed: list[Any], snapshot: str) -> dict[str, Control]:
    elements: dict[str, Control] = {}
    for each in listed[:_MOST_ELEMENTS]:
        if not isinstance(each, dict):
            continue
        token, index = each.get("element_token"), whole(each.get("element_index"))
        if not isinstance(token, str):
            token = f"{snapshot}:{index}" if index is not None else None
        if token:
            elements[token] = _control(each.get("role"), each.get("label"))
    return elements


def _control(role: Any, label: Any) -> Control:
    """The driver's word for a kind of thing stands outside any quotation, so it is kept
    only where it is a plain word. Its remark on where a thing is isn't its name."""
    plain = isinstance(role, str) and _ROLE.fullmatch(role) is not None
    named = _REMARK.sub("", label).strip() if isinstance(label, str) else label
    return Control(role=role if plain else "", label=_text(named))


def _windows_of(structured: dict[str, Any]) -> dict[str, Window]:
    listed = structured.get("windows")
    if not isinstance(listed, list):
        return {}
    return {
        str(window_id): Window(
            app=_text(each.get("app_name")),
            title=_text(each.get("title")),
            pid=whole(each.get("pid")),
        )
        for each in listed[:_MOST_WINDOWS]
        if isinstance(each, dict)
        and (window_id := whole(each.get("window_id"))) is not None
    }


def _picture_of(result: dict[str, Any]) -> bytes | None:
    """The first picture in the answer; empty where there is one that can't be read,
    which then stands in place of any older one."""
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "image":
            try:
                return base64.b64decode(str(block.get("data")), validate=True)
            except (binascii.Error, ValueError):
                return b""
    return None


def _window_id(arguments: dict[str, Any]) -> int | None:
    return whole(arguments.get("window_id"))


def whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text(value: Any) -> str:
    return clipped(value, _LABEL_CHARS) if isinstance(value, str) else ""
