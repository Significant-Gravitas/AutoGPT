"""What a browser call acts on: which page, and what that page calls each thing that the
call clicks or types into. The role and the name of a button are the page's own words."""

from urllib.parse import urlsplit

from pydantic import BaseModel

from backend.blocks._preview import ChangePreview
from backend.copilot.constants import AUTOPILOT_NAME

from .browser_acts import (
    PRESS_ON,
    VERBS,
    Act,
    Verb,
    is_enter,
    is_picking,
    leaves_the_page,
    may_send,
    moves_about,
    next_focus,
    presses_keys,
)
from .headline import headline_for
from .policy import Effect
from .refused import digest
from .seen_page import Control, SeenPage
from .subject import Subject
from .told import Told, on_card, quoted

# The judge is told all of a name that was kept, and so is the person in a line of the
# card. A headline shows less, and so does a line of what is typed.
_JUDGED_CHARS = 200
_SHOWN_CHARS = 80
# A headline names so many clicks. Of more it names none: the rest would go unnoticed.
_MOST_NAMED = 3
# Where ``browser_act`` keeps the ``mark_of`` what a call was decided on.
MARK = "seen"
# The arguments of both browser tools that the card's own words stand for, and those that
# they stand for unless what is typed is longer than a line shows.
_COVERED = ["action", "ref_scope", "target", "direction", MARK]
_TYPED_ARGUMENTS = ["actions", "value"]
_UNREAD = f"{AUTOPILOT_NAME} couldn't tell what on the page this acts on, so he asks."
_TYPED_HERE = (
    "Text was typed on this site earlier in this chat, so a click or the Enter key may "
    "send it."
)
_TYPED_HERE_ON_CARD = "Something was typed on this site earlier in this chat."


class _Said(BaseModel):
    """One act, where it is known what it acts on."""

    fact: str
    # In a headline: what it does, and to what.
    ask: str
    object: str | None
    line: str
    # Those two say all that the line does.
    is_plain: bool
    # The line shows only the start of what it types.
    is_cut: bool
    light: bool
    # It may send, open or change something, as a click does.
    may_send: bool


def browser_subject(tool_name: str, acts: list[Act], page: SeenPage | None) -> Subject:
    """With nothing told where the page, or one of the acts, could not be read."""
    # The tool's own name, so that the rules people have set on it still hold.
    subject = Subject(
        key=tool_name, name=headline_for(tool_name, {}).ask, effect=Effect.EXTERNAL
    )
    said = _all_said(acts, page) if page else []
    read = [each for each in said if each is not None]
    if page is None or not read or len(read) < len(said):
        return subject.model_copy(update={"reason": _UNREAD, "asks_each_time": True})
    lines = _card_lines(page, read)
    told = Told(
        kind="browser",
        facts=(
            f"It acts in a web browser, on the site {_host(page)}. The address of the "
            f"page is {quoted(page.url, _JUDGED_CHARS)}.",
            *[f"It will {each.fact}." for each in read],
            *([_TYPED_HERE] if page.holds_typed_text else []),
        ),
        on_card=lines,
        light=len(read) == 1 and read[0].light and not page.holds_typed_text,
    )
    return subject.model_copy(
        update={
            "told": told,
            "reason": " ".join(lines),
            "preview": _preview(page, read),
        }
    )


def mark_of(act: Act, page: SeenPage | None) -> str:
    """Stands for the page, as it was opened, and the thing on it that the act is about,
    whose number can be another thing's a moment later. Empty where nobody can say what it
    is."""
    if page is None:
        return ""
    control = page.focus if is_enter(act) and not act.target else _control(act, page)
    if control is None and (act.target or is_enter(act)):
        return ""
    thing = control and [control.role, control.label]
    return digest([page.address, page.opened, thing])[:16]


def still_open(acts: list[Act], before: SeenPage | None, url: str) -> bool:
    """Whether ``url``, which the browser shows once ``acts`` were done, is the page from
    ``before`` with all that was done on it, and not one that was opened anew."""
    if before is None or any(map(leaves_the_page, acts)):
        return False
    return before.address == SeenPage(url=url).address


def focus_after(acts: list[Act], before: SeenPage | None, url: str) -> Control | None:
    """What has the focus once ``acts`` were done and the browser shows ``url``. Another
    page starts with none that anybody can name."""
    if before is None or not still_open(acts, before, url):
        return None
    focus = before.focus
    for act in acts:
        focus = next_focus(focus, act, _control(act, before))
    return focus


def _all_said(acts: list[Act], page: SeenPage) -> list[_Said | None]:
    """In order: a key presses what the act before it left the focus on, and once one has
    left the page nobody knows what is on the next."""
    said: list[_Said | None] = []
    focus, has_left = page.focus, False
    for act in acts:
        is_blind = has_left and not moves_about(act)
        said.append(None if is_blind else _said(act, page, focus))
        focus = next_focus(focus, act, _control(act, page))
        has_left = has_left or leaves_the_page(act)
    return said


def _said(act: Act, page: SeenPage, focus: Control | None) -> _Said | None:
    if act.verb == "press" and not act.target:
        return _said_of_a_key(act, focus)
    verb = PRESS_ON if act.verb == "press" else VERBS.get(act.verb)
    if verb is None or presses_keys(act):
        return None
    if not verb.on_control:
        return _put(act, verb, None, light=verb.light)
    control = _control(act, page)
    if control is None:
        return None
    # Nobody can tell what a thing does that has no name, or one too long for a button.
    vague = not control.label or len(control.label) > _SHOWN_CHARS
    return _put(act, verb, control, light=verb.light and not vague)


def _said_of_a_key(act: Act, focus: Control | None) -> _Said | None:
    """Enter presses what has the focus. Any other key that does something, such as a
    page's own shortcut, is one that nobody can put a name to."""
    if focus is not None and (is_enter(act) or is_picking(act)):
        return _put(act, PRESS_ON, focus, light=PRESS_ON.light)
    if moves_about(act):
        return _put(act, VERBS["press"], None, light=not is_picking(act))
    return None


def _control(act: Act, page: SeenPage) -> Control | None:
    return page.controls.get(act.target[1:]) if act.target.startswith("@") else None


def _put(act: Act, verb: Verb, control: Control | None, *, light: bool) -> _Said:
    typed = on_card(act.text, _SHOWN_CHARS)
    has_text = "{text}" in verb.line and bool(act.text)
    named = _to_the_person(control, _SHOWN_CHARS) if control else ""
    in_full = _to_the_person(control, _JUDGED_CHARS) if control else ""
    it = _to_the_judge(control) if control else ""
    return _Said(
        fact=verb.fact.format(it=it, text=quoted(act.text, _JUDGED_CHARS)),
        ask=verb.ask.format(text=typed),
        object=named or (typed if has_text else "") or None,
        line=verb.line.format(it=in_full, text=typed),
        is_plain=named == in_full
        and (not (named and has_text) or "{text}" in verb.ask),
        is_cut=has_text and typed.endswith("…”"),
        light=light,
        may_send=may_send(act),
    )


def _to_the_judge(control: Control) -> str:
    if not control.label:
        return f"a {control.role} that the page gives no name"
    named = quoted(control.label, _JUDGED_CHARS)
    return f"a {control.role} that the page calls {named}"


def _to_the_person(control: Control, most: int) -> str:
    if not control.label:
        return f"a {control.role} without a name"
    return on_card(control.label, most)


def _host(page: SeenPage) -> str:
    return urlsplit(page.url).hostname or "that has no name"


def _card_lines(page: SeenPage, read: list[_Said]) -> tuple[str, ...]:
    alone = len(read) == 1 and read[0].is_plain
    sends = page.holds_typed_text and any(each.may_send for each in read)
    return (
        *(() if alone else [each.line for each in read]),
        *([_TYPED_HERE_ON_CARD] if sends else []),
    )


def _preview(page: SeenPage, read: list[_Said]) -> ChangePreview:
    """In rows and notifications the headline stands without the other lines, so it names
    each act that may send something, or says how many there are."""
    where = f"On {urlsplit(page.url).hostname or 'the open page'},"
    is_whole = not any(each.is_cut for each in read)
    covers = [*_COVERED, *(_TYPED_ARGUMENTS if is_whole else [])]
    sending = [each for each in read if each.may_send]
    if len(sending) > _MOST_NAMED:
        many = f"do {len(read)} things, {len(sending)} of which can change something"
        return ChangePreview(ask=f"{where} {many}", covers=covers)
    if len(read) > 1:
        where = f"{where} do {len(read)} things, among them:"
    *before, last = sending or read[-1:]
    named = [f"{each.ask} {each.object or ''}".strip() for each in before]
    first = f" {', '.join(named)} and" if named else ""
    return ChangePreview(
        ask=f"{where}{first} {last.ask}",
        object=(last.object or "").strip("“”") or None,
        covers=covers,
    )
