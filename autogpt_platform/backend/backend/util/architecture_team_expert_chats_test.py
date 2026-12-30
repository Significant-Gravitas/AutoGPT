import ast

from backend.util.architecture_team_expert_connections_test import _modules

# ---------------------------------------------------------------------------
# Rule: code that reads a person's chats says what it does with a team's expert
# ---------------------------------------------------------------------------
#
# Motivation: a chat with an expert a team owns is the person's, but it holds what
# the team's accounts answered. So it is read by the person and by its own turns,
# and never by their Otto, their experts, their memory or their skills, which work
# with what is the person's own. `ChatSessionMetadata.team_expert` marks it, also
# once its expert is gone. Forgetting to look at the mark shows nothing at run
# time, so whatever reads chats by a list or by an id is named here first.

_LISTS_OR_PAGES = {
    "get_chat_messages_paginated",
    "get_user_chat_sessions",
    "get_user_sessions",
    "list_recent_chat_sessions",
}
_BY_ID = {"get_chat_session", "get_chat_session_metadata"}
# What a turn can reach with an id the model gives it.
_TURNS_REACH = ("api/external/", "blocks/", "copilot/tools/")

_LOOKS = {"team_expert", "chat_in_reach", "reaches_chat", "keeps_tasks"}
# Looks at the mark and leaves these chats out, by itself or by the rule in
# `copilot/expert_reach.py` or, for tasks, `copilot/tasks/whose.py`.
_LEAVES_THEM_OUT = {
    "copilot/dream/fetch.py",
    "copilot/tasks/keeper.py",
    "copilot/tasks/starter.py",
    "copilot/tools/expert_chats.py",
    "copilot/tools/find_session.py",
    "copilot/tools/get_sub_session_result.py",
    "copilot/tools/message_session.py",
    "platform_linking/chat.py",
}
# Brings what the person's other chats say, or only their titles, into the one it is
# called in, so it also asks whether others read that one.
_TELLS_WHAT_CHATS_SAY = {
    "copilot/tools/expert_chats.py",
    "copilot/tools/find_session.py",
}
# Gets to none, or may read them, and why.
_NEEDS_NO_LOOK = {
    # The person's own page, search and phone.
    "api/features/chat/routes.py",
    "api/features/search/service.py",
    "notifications/push/triggers.py",
    # The chat's own turn.
    "copilot/at_reset.py",
    "copilot/sdk/service.py",
    "copilot/transcript.py",
    # A link to it isn't made. A run of its routine is read by its team, which
    # `experts/team_routine_reading.py` checks.
    "copilot/sharing/db.py",
    # Asks for the chats of one expert of the person's own.
    "api/features/experts/kickoff.py",
    "copilot/tools/delegate_to_expert.py",
    "copilot/tools/expert_delegation.py",
    "copilot/tools/routines.py",
    # A child the tool that asks has checked already, or made itself for an expert of
    # the person's own.
    "copilot/tools/delegated_answer.py",
    "copilot/tools/stopped_sub_session.py",
    # Learns only from a chat of the scope it learns for, and a team's expert has
    # none.
    "copilot/learning/chat_source.py",
    # Takes only a chat with the same expert as its own. A turn in one whose
    # expert is gone is refused.
    "copilot/tools/run_sub_session.py",
    "copilot/tools/schedule_followup.py",
    # Only one that an automation started.
    "blocks/autopilot.py",
    # The chat the call is made in.
    "copilot/tools/expert_proposal.py",
    # A test recording.
    "copilot/stream_drift/recording.py",
    # Read the chat a task of the person's own is in, and no task is kept in a
    # chat with a team's expert (`copilot/tasks/whose.py`).
    "copilot/tasks/opening.py",
    "copilot/tasks/plain_titles.py",
    # The readers themselves (`copilot/db.py` only defines them).
    "copilot/model.py",
    "data/db_manager.py",
}


def test_every_reader_of_a_persons_chats_says_what_it_does_with_a_teams_expert():
    reads = set[str]()
    for path, tree in _modules():
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
        }
        if names & _LISTS_OR_PAGES or (
            names & _BY_ID and path.startswith(_TURNS_REACH)
        ):
            reads.add(path)
            if path in _LEAVES_THEM_OUT:
                assert names & _LOOKS, f"{path} no longer looks at the mark"
            if path in _TELLS_WHAT_CHATS_SAY:
                assert "is_multiplayer" in names, f"{path} tells it to others"
    known = _LEAVES_THEM_OUT | _NEEDS_NO_LOOK
    assert reads == known, (
        "Code that reads a person's chats changed. A chat with an expert a team "
        "owns (session.metadata.team_expert) must not reach the person's Otto, "
        "experts, memory or skills: leave it out, or say why it can't get there.\n"
        f"  new: {sorted(reads - known)}\n"
        f"  gone: {sorted(known - reads)}"
    )
