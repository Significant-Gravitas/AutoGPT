"""Slash-command skill invocation: ``/skill-name arguments`` in a chat message.

Many catalog skills were written for Claude Code, where a user types
``/fix-issue 123`` and the skill's instructions arrive with ``123`` filled
in. This module parses that syntax and renders the skill body with the same
argument rules Claude Code documents at
https://code.claude.com/docs/en/skills.md, so those skills behave the same
here without editing their text:

- ``$ARGUMENTS`` is the whole argument string as typed.
- ``$ARGUMENTS[N]`` and ``$N`` are 0-based positional arguments, split with
  shell-style quoting (``"hello world"`` is one argument).
- Names from the ``arguments`` frontmatter map to positions in order, and a
  missing one expands to an empty string.
- A positional placeholder with no argument stays in the text unchanged.
- A single backslash escapes a placeholder (``\\$1.00`` renders ``$1.00``).
- Arguments that no placeholder received are appended as
  ``ARGUMENTS: <input>`` so the model still sees them.
- Argument values are inserted literally, never expanded again.
"""

import logging
import re
import shlex
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict

from backend.copilot.model import ChatMessage
from backend.copilot.service import (
    SKILL_INVOCATION_TAG,
    persist_current_user_message,
    split_leading_server_blocks,
    strip_server_injected_tags,
)
from backend.copilot.tools import skills as skill_registry
from backend.copilot.tools.skills import (
    LoadedSkillPackage,
    ParsedSkill,
    get_default_skill_with_body,
    list_user_skills,
    resolve_skill_scope,
)
from backend.integrations.credential_scope import acting_team_expert

logger = logging.getLogger(__name__)

_SLUG = re.compile(r"[a-z0-9_-]+")

# A command name: the skill slug, an upstream alias, or a plugin-namespaced
# name such as ``commercial-legal:amendment-history``.
_INVOCATION = re.compile(r"^/([A-Za-z0-9][A-Za-z0-9_.:-]*)(?:\s+(.*))?$", re.DOTALL)

# ``(\\*)`` captures the backslashes in front so a single one can escape the
# placeholder while ``\\`` and longer runs leave it live; a match starts only
# where a run of backslashes starts.
_PLACEHOLDER = re.compile(
    r"(?<!\\)(\\*)\$(?:ARGUMENTS\[(\d+)\]|(ARGUMENTS)\b|(\d+)|([A-Za-z_][A-Za-z0-9_]*))"
)


# A full-size body with a full-size message filled in twice fits.
MAX_RENDERED_BODY_CHARS = 200_000


class SkillRenderTooLargeError(ValueError):
    """Filling in the arguments would pass ``MAX_RENDERED_BODY_CHARS``."""

    def __init__(self, chars: int) -> None:
        super().__init__(f"the render claimed {chars} characters")
        # What the render had claimed of the budget when it ran out.
        self.chars = chars


class SkillInvocation(BaseModel):
    """A message that asks to run a skill by name."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: str


def parse_skill_invocation(message: str) -> SkillInvocation | None:
    """The skill invocation a message starts with, or None.

    Only a message whose first character is ``/`` counts, so a path or URL
    later in ordinary prose never triggers a skill.
    """
    match = _INVOCATION.match(message.strip())
    if not match:
        return None
    return SkillInvocation(
        name=match.group(1), arguments=(match.group(2) or "").strip()
    )


def argument_names(frontmatter: Mapping[str, Any]) -> list[str]:
    """The ``arguments`` frontmatter as a list of names.

    Claude Code accepts a YAML list or a space-separated string.
    """
    value = frontmatter.get("arguments")
    if isinstance(value, str):
        return value.split()
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def split_arguments(arguments: str) -> list[str]:
    """Positional arguments, with shell-style quoting.

    Unbalanced quotes fall back to plain whitespace splitting rather than
    failing the whole invocation.
    """
    try:
        return shlex.split(arguments)
    except ValueError:
        return arguments.split()


def render_skill_body(body: str, arguments: str, names: list[str]) -> str:
    """The skill body with its argument placeholders filled in.

    Raises ``SkillRenderTooLargeError`` when it would pass
    ``MAX_RENDERED_BODY_CHARS``.
    """
    positional = split_arguments(arguments) if arguments else []
    named = {name: index for index, name in enumerate(names)}
    received = False
    room = MAX_RENDERED_BODY_CHARS - len(body)

    def insert(value: str, replaced: str = "") -> str:
        nonlocal room
        # Net: what *replaced* takes out of the text pays for what goes in.
        room -= len(value) - len(replaced)
        # A later substitution can shrink the text too, by at most the body's
        # own length, so only a wider overrun proves the finished render fails.
        if room + len(body) < 0:
            raise SkillRenderTooLargeError(MAX_RENDERED_BODY_CHARS - room)
        return value

    def substitute(match: re.Match[str]) -> str:
        nonlocal received
        backslashes, bracket_index, whole, digit_index, name = match.groups()
        token = match.group(0)[len(backslashes) :]
        if name is not None and name not in named:
            # Not one of ours: leave ``$word`` and any backslash alone.
            return match.group(0)
        if len(backslashes) == 1:
            return insert(token, match.group(0))
        if whole is not None:
            received = True
            return backslashes + insert(arguments, token)
        index = bracket_index or digit_index
        if index is not None:
            try:
                position = int(index)
            except ValueError:
                # Python refuses a decimal string past 4,300 digits and a body
                # can hold one; an index we cannot read is left as written.
                return match.group(0)
            if position >= len(positional):
                return match.group(0)
            received = True
            return backslashes + insert(positional[position], token)
        # A declared name counts as receiving even when its position is empty.
        if name is None:
            return match.group(0)
        received = True
        position = named[name]
        value = positional[position] if position < len(positional) else ""
        return backslashes + insert(value, token)

    rendered = _PLACEHOLDER.sub(substitute, body)
    if arguments and not received:
        kept = rendered.rstrip()
        rendered = kept + insert(f"\n\nARGUMENTS: {arguments}", rendered[len(kept) :])
    if room < 0:
        raise SkillRenderTooLargeError(len(rendered))
    return rendered


class InvocableSkill(BaseModel):
    model_config = ConfigDict(frozen=True)

    skill: ParsedSkill
    # Built-in skills have no workspace folder to point the model at.
    is_default: bool
    # A user skill's package, copied into the turn's working directory the
    # way ``read_skill`` copies it; None for a built-in skill.
    package: LoadedSkillPackage | None = None


def get_persisted_skill_invocation(
    message: str | None, session_messages: list[ChatMessage]
) -> str | None:
    """Recover the current row's expansion when retrying the same command."""
    if not session_messages:
        return None
    current = session_messages[-1]
    if current.role != "user" or current.sequence is None or not current.content:
        return None
    prefix, text = split_leading_server_blocks(current.content)
    if f"<{SKILL_INVOCATION_TAG}>" not in prefix:
        return None
    if message and message != text:
        return None
    return current.content


async def resolve_invocable_skill(
    user_id: str,
    expert_id: str | None,
    name: str,
    session_id: str,
    *,
    organization_id: str | None = None,
) -> InvocableSkill | None:
    """The chat's skill a ``/name`` command runs, or None.

    Looks the name up as a slug among the session owner's skills, then the
    built-ins, then as an alias. A skill whose frontmatter sets
    ``user-invocable: false`` cannot be run this way. A user skill is loaded
    the way ``read_skill`` loads it, its package files copied into the turn's
    working directory included.
    """
    wanted = name.strip().lower()
    scope = await resolve_skill_scope(
        user_id, expert_id, organization_id=organization_id
    )
    owned = await list_user_skills(
        user_id, expert_id, scope, organization_id=organization_id
    )
    selected = next((entry for entry in owned if entry.name == wanted), None)
    found: InvocableSkill | None = None
    if selected is None and _SLUG.fullmatch(wanted):
        if skill := get_default_skill_with_body(wanted):
            found = InvocableSkill(skill=skill, is_default=True)
    if selected is None and found is None:
        selected = next((entry for entry in owned if wanted in entry.aliases), None)
    if selected is not None:
        found = InvocableSkill(skill=selected, is_default=False)
    if found is None or found.skill.extra.get("user-invocable") is False:
        return None
    if not found.is_default:
        manager, raw = await skill_registry.read_skill_for_load(
            user_id, expert_id, found.skill.name, scope, organization_id=organization_id
        )
        text = raw.decode("utf-8")
        parsed = skill_registry.parse_skill_markdown(
            text, fallback_name=found.skill.name
        )
        if parsed is None or parsed.extra.get("user-invocable") is False:
            return None
        try:
            loaded = await skill_registry.resolve_loaded_skill_version(
                user_id,
                expert_id,
                found.skill.name,
                text,
                manager=manager,
                organization_id=organization_id,
            )
            package = await skill_registry.materialise_skill_package(
                manager,
                expert_id=expert_id,
                name=found.skill.name,
                session_id=session_id,
                version_files=loaded.files,
                shared=skill_registry.shared_refs(parsed.extra),
                body=parsed.body,
            )
        except skill_registry.SkillPackageLoadError as exc:
            # A shared file the skill needs is missing or unreadable, or
            # takes it over the size cap: the caller tells the model why.
            # Other package failures (changed while loading, listing down)
            # pass the command through as typed.
            if (
                exc.error.startswith("skill_shared")
                or exc.error == "skill_package_too_large"
            ):
                raise
            return None
        except (
            skill_registry.SkillUsePausedError,
            skill_registry.SkillWriteLockError,
        ):
            return None
        await skill_registry.record_skill_loaded(
            user_id,
            expert_id,
            found.skill.name,
            version_id=loaded.version_id,
            session_id=session_id,
            organization_id=organization_id,
        )
        found = InvocableSkill(skill=parsed, is_default=False, package=package)
    return found


def render_invocation(found: InvocableSkill, invocation: SkillInvocation) -> str:
    """What the model reads for a ``/name`` command: the skill's
    instructions with the arguments filled in, and where its files are."""
    skill = found.skill
    body = render_skill_body(
        skill.body, invocation.arguments, argument_names(skill.extra)
    )
    lines = [
        f"The user ran /{invocation.name}, which loads the '{skill.name}' skill. "
        "Follow its instructions below for this request."
    ]
    package = found.package
    if package is not None:
        lines.extend(package.notes)
        if package.package_dir:
            # Claude Code's name for the skill's directory: here, the copy
            # in the shell's working directory that read_skill also makes.
            body = body.replace("${CLAUDE_SKILL_DIR}", package.package_dir)
            # A body at the cap can hold thousands of the placeholder, each
            # growing by the directory's length, so the cap is read again.
            if len(body) > MAX_RENDERED_BODY_CHARS:
                raise SkillRenderTooLargeError(len(body))
            lines.append(
                f"If they are gone on a later turn, read_skill('{skill.name}') "
                "copies them there again."
            )
    return "\n".join(lines) + "\n\n" + strip_server_injected_tags(body).strip()


async def inject_skill_invocation(
    message: str,
    session_id: str,
    session_messages: list[ChatMessage],
    *,
    user_id: str | None,
    expert_id: str | None,
    organization_id: str | None = None,
) -> str | None:
    """Expand a ``/name arguments`` command in the current user message.

    *message* is the current turn's user message as the model will see it,
    possibly already prefixed with server-injected context blocks. When its
    own text starts with a command naming one of the chat's skills, a
    ``<skill_invocation>`` block carrying the rendered skill goes in front of
    that text and the result is persisted as the turn's user row, so the
    skill stays in context and the chat still shows what the user typed.

    Returns the new message, or None when there is nothing to expand. A failed lookup
    leaves the message unchanged; persistence failures raise before sending. A
    skill too long once its arguments are filled in is logged and replaced by
    a note asking the model to tell the user. A team's expert expands none: a
    skill is one person's.
    """
    if not user_id or acting_team_expert() is not None:
        return None
    prefix, text = split_leading_server_blocks(message)
    invocation = parse_skill_invocation(text)
    # A message rebuilt from history already carries its expansion.
    if invocation is None or f"<{SKILL_INVOCATION_TAG}>" in prefix:
        return None
    found: InvocableSkill | None = None
    rendered: str | None = None
    try:
        found = await resolve_invocable_skill(
            user_id,
            expert_id,
            invocation.name,
            session_id,
            organization_id=organization_id,
        )
    except skill_registry.SkillPackageLoadError as exc:
        logger.warning(f"[skills] /{invocation.name} not expanded: {exc.error}")
        rendered = (
            f"The user ran /{invocation.name}, but the skill was not loaded "
            f"({exc.error}). {exc.message} Tell the user."
        )
    except Exception:
        logger.exception("[skills] could not resolve /%s", invocation.name)
        return None
    if rendered is None:
        if found is None:
            return None
        try:
            rendered = render_invocation(found, invocation)
        except SkillRenderTooLargeError as exc:
            rendered = _too_large_note(found, invocation, exc, user_id, session_id)
    block = f"<{SKILL_INVOCATION_TAG}>\n{rendered}\n</{SKILL_INVOCATION_TAG}>\n\n"
    return await persist_current_user_message(
        session_id,
        session_messages,
        prefix + block + text,
        "inject_skill_invocation",
        require_persistence=True,
    )


def _too_large_note(
    found: InvocableSkill,
    invocation: SkillInvocation,
    exc: SkillRenderTooLargeError,
    user_id: str,
    session_id: str,
) -> str:
    """The note that stands in for a skill too long once its arguments are in."""
    # ERROR so Sentry raises an event for it; not logger.exception, whose
    # frame locals would carry the user's arguments to Sentry.
    logger.error(
        f"[skills] /{invocation.name} not expanded: rendering skill "
        f"'{found.skill.name}' claimed {exc.chars:,} characters against a "
        f"cap of {MAX_RENDERED_BODY_CHARS:,} "
        f"(user_id={user_id} session_id={session_id})"
    )
    return (
        f"The user ran /{invocation.name}, but the '{found.skill.name}' skill "
        f"with these arguments filled in would be longer than "
        f"{MAX_RENDERED_BODY_CHARS:,} characters, so it was not loaded. Tell "
        "the user, and ask them to shorten the arguments; the skill can "
        "fill them in more than once, so a small cut may be enough."
    )
