from urllib.parse import parse_qs, urlsplit

from backend.util.tenancy_urls import ORGANIZATION_HOME, copilot_path

from .card_link import task_card_path


def test_a_task_link_opens_its_chat_in_the_chats_own_workspace():
    path = task_card_path("chat-1", "task-9", organization_id="org-a", team_id="team-b")

    assert path == f"{copilot_path('chat-1', 'org-a', 'team-b')}#task-task-9"


def test_a_link_from_the_task_email_says_so_and_keeps_the_workspace():
    path = task_card_path(
        "chat-1",
        "task-9",
        organization_id="org-a",
        team_id=None,
        email_id="mail-1",
        link="task",
    )

    parts = urlsplit(path)
    query = parse_qs(parts.query)
    assert parts.path == "/copilot" and parts.fragment == "task-task-9"
    assert query["sessionId"] == ["chat-1"]
    assert query["organizationId"] == ["org-a"]
    assert query["teamId"] == [ORGANIZATION_HOME]
    assert (query["task"], query["from"], query["email"], query["link"]) == (
        ["task-9"],
        ["task_email"],
        ["mail-1"],
        ["task"],
    )
