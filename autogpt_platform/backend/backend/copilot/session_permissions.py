"""What a session may call, derived from the session itself.

A leaf module on purpose: it depends on the models and ``permissions`` only,
never on ``copilot.tools``. Anything that dispatches a turn on a session has
to resolve that session's own permissions, and tools are among those callers —
so keeping this out of ``builder_context`` (which imports three tool modules)
is what lets ``copilot/tools/message_session.py`` reuse it without closing an
import cycle.
"""

from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatSessionInfo
from backend.copilot.permissions import CopilotPermissions

# Tools hidden from builder-bound sessions: ``create_agent`` /
# ``customize_agent`` would mint a new graph (panel is bound to one),
# and ``get_agent_building_guide`` duplicates bytes already in the
# system-prompt suffix. Everything else (find_capability, find_agent, …)
# stays available so the LLM can look up ids instead of hallucinating.
BUILDER_BLOCKED_TOOLS: tuple[str, ...] = (
    "create_agent",
    "customize_agent",
    "get_agent_building_guide",
)

# The only tools an onboarding interview may call: the inverse of the
# builder's blacklist, because the interviewer's whole job is the
# conversation, and every declared tool is schema the model reads before its
# first token. ``ask_question`` puts tappable choices in front of someone
# giving one-word answers, and ``end_interview`` is Otto's end signal, which
# closes the interview on the first task the person agreed their team starts
# on. Two read-only lookups cost nothing per call: ``web_fetch`` reads a
# public page the person names as their own, and ``find_capability`` checks
# that the platform connects to a tool they named before Otto names it; each
# is bounded per interview in code (``tools.interview_lookups``). All four
# are in the eager core, so none needs ``run_capability``.
# Two tools are left out on purpose:
# - ``add_understanding``: the profile is written once the interview is over,
#   from what the user said (``onboarding_dump.interview``), not from fields
#   the model composes mid-call, before the user has confirmed anything.
# - ``memory_store``: an interview's words reach memory once, when the take
#   is handed off (``onboarding_dump.service``); the turns themselves neither
#   read nor write memory.
# Both are deferred tools as well, so allowing either would also hand the
# model ``run_capability`` (``permissions._with_implied_grants``).
ONBOARDING_INTERVIEW_ALLOWED_TOOLS: tuple[str, ...] = (
    "ask_question",
    "end_interview",
    "web_fetch",
    "find_capability",
)


# All that a team's expert may do, which is less than a private one may. A list of
# what is allowed, so a tool nobody has thought about stays closed. Left out: the
# person's memory, skills, workflows, schedules, folders and other chats; handing
# work over, either way; and changing the expert, which its managers do on its
# page, except for its routines, which they can set up here too.
# ``tools/base.py`` refuses the rest however it's called.
TEAM_EXPERT_ALLOWED_TOOLS: tuple[str, ...] = (
    "TodoWrite",
    "ask_question",
    "bash_exec",
    "connect_integration",
    "delete_workspace_file",
    "describe_capability",
    "desktop_browser",
    "find_capability",
    "get_doc_page",
    "get_platform_info",
    "list_routines",
    "list_workspace_files",
    "read_workspace_file",
    "render_ui",
    "resume_capability",
    "run_agent",
    "run_block",
    "run_capability",
    "run_mcp_tool",
    "schedule_routine",
    "search_docs",
    "start_desktop",
    "view_agent_output",
    "web_fetch",
    "web_search",
    "write_workspace_file",
)
# What it may do in a run of one of its routines, which nobody watches. Left out of the
# above: the shell and the desktop, whose computer has a network of its own; asking or
# showing somebody something; connecting an account; deleting a file; and routines, so
# that none sets up another. ``gate/unwatched.py`` says which calls of the rest may run.
_NOT_IN_A_ROUTINES_RUN: frozenset[str] = frozenset(
    {
        "ask_question",
        "bash_exec",
        "connect_integration",
        "delete_workspace_file",
        "desktop_browser",
        "list_routines",
        "render_ui",
        "resume_capability",
        "schedule_routine",
        "start_desktop",
    }
)
TEAM_ROUTINE_ALLOWED_TOOLS: tuple[str, ...] = (
    *(name for name in TEAM_EXPERT_ALLOWED_TOOLS if name not in _NOT_IN_A_ROUTINES_RUN),
    "read_last_result",
)
# Those the SDK brings itself. They work on the chat's own box, by no rule of a run, so a
# run has none of them.
_TEAM_EXPERT_SDK_TOOLS: tuple[str, ...] = ("Edit", "Glob", "Grep", "Read", "Write")


def is_unwatched_run(session: ChatSessionInfo) -> bool:
    """Whether the chat is a run of a team expert's routine, with nobody in it."""
    return bool(session.metadata.team_expert and session.metadata.team_routine_id)


def team_expert_tools(session: ChatSessionInfo) -> tuple[str, ...]:
    """What the team's expert the chat is with may call in it."""
    if is_unwatched_run(session):
        return TEAM_ROUTINE_ALLOWED_TOOLS
    return TEAM_EXPERT_ALLOWED_TOOLS


def resolve_session_permissions(
    session: ChatSessionInfo | None,
) -> CopilotPermissions | None:
    """The tool filter a session's own kind or binding implies, or ``None``
    (unrestricted) for an ordinary chat.

    An onboarding interview gets the :data:`ONBOARDING_INTERVIEW_ALLOWED_TOOLS`
    whitelist, a chat with a team's expert :func:`team_expert_tools`; a
    builder-bound session gets the :data:`BUILDER_BLOCKED_TOOLS` blacklist. Reads
    ``metadata`` only — works on either the bare ``ChatSessionInfo`` (no messages)
    or the full ``ChatSession``.
    """
    if session is None:
        return None
    if session.metadata.kind == ONBOARDING_INTERVIEW_KIND:
        return CopilotPermissions(
            tools=list(ONBOARDING_INTERVIEW_ALLOWED_TOOLS),
            tools_exclude=False,
        )
    if session.metadata.team_expert:
        from_the_sdk = () if is_unwatched_run(session) else _TEAM_EXPERT_SDK_TOOLS
        return CopilotPermissions(
            tools=[*team_expert_tools(session), *from_the_sdk],
            tools_exclude=False,
        )
    if not session.metadata.builder_graph_id:
        return None
    return CopilotPermissions(
        tools=list(BUILDER_BLOCKED_TOOLS),
        tools_exclude=True,
    )
