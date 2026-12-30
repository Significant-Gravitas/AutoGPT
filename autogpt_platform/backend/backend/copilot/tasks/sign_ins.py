"""A sign-in a task waits on: the app the "Connect your apps" answer names,
and the words the task's record keeps for it ("You to connect GitHub").

A task that needs a sign-in keeps the app in its ``waiting_on`` words, so
every reader of those words (level 1, the views, Home's card, Otto's email)
names it without a column of its own. A sign-in that names no app, or names
one a card may not show, keeps the plain words (``words.SIGN_IN``). Pure.
"""

from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.rows import ToolCall
from backend.copilot.tasks.words import SIGN_IN, card_line
from backend.data.expert_task_models import (
    QUESTION_ASK,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskStep,
)

SIGN_IN_PREFIX = "You to connect "
# Why a sign-in asked during the reply took the task back to Working
# (``early_writes.sign_in_write``).
SIGN_IN_ASKED = "sign_in_asked"
# The most apps one sign-in's words name; past it, the plain words.
_MAX_APPS = 2
APP_MAX_CHARS = 40
# Providers whose name says nothing a person would know the app by: an MCP
# server's and a web request's credentials, and one no block declared.
_NAMELESS = frozenset({"mcp", "http", "unknown"})
# How the chat's "Connect your apps" card names these apps, where the answer's
# own name is the provider key title-cased ("Github"). Mirrors
# PROVIDER_DISPLAY_NAME_OVERRIDES in the frontend's
# src/components/contextual/IntegrationsPanel/helpers.ts.
_SHOWN_NAMES = {
    "aiml_api": "AI/ML API",
    "anysearch": "AnySearch",
    "github": "GitHub",
    "google": "Google",
    "google_maps": "Google Maps",
    "hubspot": "HubSpot",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openweathermap": "OpenWeatherMap",
    "e2b": "E2B",
    "d_id": "D-ID",
    "dataforseo": "DataForSEO",
    "heygen": "HeyGen",
    "ideogram": "Ideogram",
    "jina": "Jina",
    "linkedin": "LinkedIn",
    "twitter": "X",
    "zerobounce": "ZeroBounce",
}


def sign_in_line(app: str | None) -> str:
    """What a task waiting on a sign-in for *app* waits on."""
    return f"{SIGN_IN_PREFIX}{app}" if app else SIGN_IN


def is_sign_in(words: str | None) -> bool:
    """Whether a task waiting on *words* waits on a sign-in."""
    return bool(words and words.startswith(SIGN_IN_PREFIX))


def sign_in_app(words: str | None) -> str | None:
    """The app a task waiting on *words* needs connected; None for the plain
    words, or words of another ask."""
    if not words or not words.startswith(SIGN_IN_PREFIX) or words == SIGN_IN:
        return None
    return words[len(SIGN_IN_PREFIX) :] or None


def app_named(call: ToolCall) -> str | None:
    """The app a "Connect your apps" answer asks for, as its card names it:
    one name, or two joined with "and"; None for any other answer, a login
    with no app, or more apps than a line names. A name a card may not show
    (off the copy rules, an address) or one that says nothing (an MCP
    server, a web request) is left out."""
    if call.result_type != "setup_requirements":
        return None
    setup = (call.result or {}).get("setup_info")
    requirements = setup.get("requirements") if isinstance(setup, dict) else None
    entries = (
        requirements.get("credentials") if isinstance(requirements, dict) else None
    )
    if not isinstance(entries, list):
        return None
    names: list[str] = []
    for entry in entries:
        name = _shown_name(entry)
        if name and name not in names:
            names.append(name)
    if not names or len(names) > _MAX_APPS:
        return None
    return " and ".join(names)


def asked_during_the_reply(task: ExpertTask) -> bool:
    """A sign-in recorded on a task still stored Working: the start during
    the reply wrote it the moment "Connect your apps" showed (``early``),
    and nothing the task needs it for runs until the person connects it, so
    the task needs them now, while the reply goes on. Never beside a full set
    of ticked steps: the work finished without it."""
    return (
        task.status == ExpertTaskStatus.WORKING
        and is_sign_in(task.waiting_on)
        and not all_done(task.steps)
    )


def finished_without_it(
    steps: Sequence[ExpertTaskStep], *, completed: bool, filed_after: bool
) -> bool:
    """Whether the work finished without the sign-in it asked for: every
    step is ticked, or, for work with no steps, the turn completed after
    saving a file past the ask."""
    if steps:
        return all_done(steps)
    return completed and filed_after


def reopened_from_question(events: Sequence[ExpertTaskEvent], turn_id: str) -> bool:
    """Whether a sign-in asked during *turn_id*'s reply took the task off
    the question it waited on (``early_writes.sign_in_write``): that write
    logs, in the turn, the move to Working and the person's answer."""
    turn = [event for event in events if event.turn_id == turn_id]
    moved = any(
        event.kind == "status_changed" and event.data.get("reason") == SIGN_IN_ASKED
        for event in turn
    )
    answered = any(
        event.kind == "answered" and event.data.get("kind") == QUESTION_ASK
        for event in turn
    )
    return moved and answered


def all_done(steps: Sequence[ExpertTaskStep]) -> bool:
    return bool(steps) and all(step.state == "done" for step in steps)


def _shown_name(entry: object) -> str | None:
    """The app's name as the chat's card shows it: its own spelling for the
    apps that have one ("GitHub", "X"), else the name the answer gives."""
    if not isinstance(entry, dict):
        return None
    key = entry.get("provider")
    provider = key.strip().lower() if isinstance(key, str) else ""
    name = _SHOWN_NAMES.get(provider, entry.get("provider_name"))
    if provider in _NAMELESS or not isinstance(name, str):
        return None
    return card_line(name, APP_MAX_CHARS)
