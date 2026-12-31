"""The page that Otto's browser last showed: its address, what it calls each thing that can
be clicked there, what has the focus, and where something was typed.

Both browser tools name a button only by its number in the newest snapshot ("e12"). What
that is gets kept here, so that a judge and the person on a card can be told.
"""

import contextlib
import logging
from secrets import token_hex
from typing import Any
from urllib.parse import urldefrag, urlsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.data.redis_client import get_redis_async

from .told import clipped

logger = logging.getLogger(__name__)

_PAGE, _TYPED = "copilot:gate:seen-page:", "copilot:gate:typed-on:"
# As long as the refs of the desktop's browser hold.
_PAGE_SECONDS = 60 * 60
# A desktop keeps what was typed for as long as it lives, also while it sleeps.
_TYPED_SECONDS = 30 * 24 * 60 * 60
# Typed into a page whose address could not be read: it counts everywhere.
_ANYWHERE = "?"
_MOST_CONTROLS = 600
_LABEL_CHARS = 200
# By browser, the sites on which something was typed that isn't noted yet. It counts all the
# same, and what a write that failed has left here goes with the next one.
_not_noted: dict[str, set[str]] = {}


class Control(BaseModel):
    model_config = ConfigDict(frozen=True)

    # A button, a link, a text box.
    role: str
    # What the page calls it; empty where it has no name.
    label: str = ""


class SeenPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    # By ref.
    controls: dict[str, Control] = {}
    # What the browser gave out with these refs, where it checks them by one.
    scope: str = ""
    # What the Enter key would press; None where nobody can say.
    focus: Control | None = None
    # The sites on which something was typed or picked in this chat.
    typed_on: frozenset[str] = frozenset()
    # Another one each time the page is opened: nothing that was done on it is left then.
    opened: str = ""

    @property
    def address(self) -> str:
        """Without the part after "#", which a page changes while it stays the same."""
        return urldefrag(self.url).url

    @property
    def holds_typed_text(self) -> bool:
        """A click may send what was typed: a form can go on over several pages."""
        return bool(self.typed_on & {_ANYWHERE, _site(self.url)})


def desktop_key(sandbox_id: str) -> str:
    return f"desktop:{sandbox_id}"


def chat_key(session_id: str) -> str:
    return f"chat:{session_id}"


async def keep(
    key: str,
    url: str,
    refs: dict[str, Any] | None,
    *,
    typed_at: tuple[str, ...] = (),
    focus: Control | None = None,
    scope: str = "",
    opened: str = "",
) -> SeenPage:
    """The page as the browser shows it now, with no address where it could not be read.
    ``refs`` is the browser tool's own map of what has a number, never read from the
    snapshot's text, which a page can write lines into. None where nobody looked again:
    a number still stands for what the last look gave it to. ``typed_at``: the pages on
    which the call that led here may have typed or picked something, empty for an unknown
    one. ``opened`` is the page's own from before, where it is still open.
    """
    if refs is None:
        before = await last(key)
        controls = before.controls if before else {}
    else:
        controls = _controls(refs)
    page = SeenPage(
        url=url,
        controls=controls,
        scope=scope,
        focus=focus,
        opened=opened or token_hex(8),
    )
    await note_typing(key, *typed_at)
    kept = page.model_dump_json(exclude={"typed_on"})
    try:
        await (await get_redis_async()).setex(_PAGE + key, _PAGE_SECONDS, kept)
    except Exception:
        logger.warning(f"Gate could not keep the page of {key}", exc_info=True)
        # The older page would lend its names to this one's buttons.
        await forget(key)
    return page


async def note_typing(key: str, *urls: str) -> None:
    """Something may be typed or picked on these pages from now on, an empty one being an
    unknown one. Said before it is done, it holds also where the call is stopped half way.
    """
    for url in urls:
        _not_noted.setdefault(key, set()).add(_site(url) or _ANYWHERE)
    if not (sites := _not_noted.get(key)):
        return
    try:
        redis = await get_redis_async()
        async with redis.pipeline(transaction=True) as pipe:
            for site in sites:
                pipe.hset(_TYPED + key, site, "1")
            pipe.expire(_TYPED + key, _TYPED_SECONDS)
            await pipe.execute()
    except Exception:
        logger.warning(f"Gate could not note the typing of {key}", exc_info=True)
        return
    _not_noted.pop(key, None)


async def forget(key: str) -> None:
    """Nobody can say any longer what the browser shows. What was typed still counts, as a
    site can have kept it."""
    with contextlib.suppress(Exception):
        await (await get_redis_async()).delete(_PAGE + key)


async def last(key: str) -> SeenPage | None:
    """None where nobody can say which page it is: nothing on it has a name then."""
    try:
        redis = await get_redis_async()
        kept = await redis.get(_PAGE + key)
        page = SeenPage.model_validate_json(kept) if kept else None
        if page is None or not page.url:
            return None
        typed_on = await redis.hgetall(_TYPED + key)
    except ValidationError:
        # Kept by another version of this. What it says is not for the log.
        return None
    except Exception:
        logger.warning(f"Gate could not read the page of {key}", exc_info=True)
        return None
    known = frozenset(typed_on) | _not_noted.get(key, set())
    return page.model_copy(update={"typed_on": known})


def _controls(refs: dict[str, Any]) -> dict[str, Control]:
    named = [(ref, about) for ref, about in refs.items() if isinstance(about, dict)]
    return {
        ref: Control(
            role=_role(about.get("role")),
            label=clipped(str(about.get("name") or ""), _LABEL_CHARS),
        )
        for ref, about in named[:_MOST_CONTROLS]
    }


def _role(given: Any) -> str:
    """The browser's own word for a kind of thing, which stands outside any quotation."""
    return given if isinstance(given, str) and given.isalpha() else "thing"


def _site(url: str) -> str:
    """The last two parts of its host: a form can go on from www. to pay. of a site. Where
    that joins two sites, a click on the other one is looked at more closely, no less.
    """
    return ".".join((urlsplit(url).hostname or "").split(".")[-2:])
