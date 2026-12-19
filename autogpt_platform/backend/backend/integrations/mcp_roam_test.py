import pytest

from backend.integrations.mcp_catalog import (
    get_mcp_catalog_entry_for_url,
    get_mcp_effect_maps,
    mcp_tool_effect,
)

ROAM_URL = "https://api.ro.am/mcp"


def test_roam_signs_in_or_takes_a_personal_access_token():
    entry = get_mcp_catalog_entry_for_url(ROAM_URL)

    assert entry is not None
    assert entry.name == "mcp_roam"
    assert entry.display_name == "Roam"
    assert entry.mcp_server.icon_id == "roam"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    # Roam's resource advertises the scope set that covers every tool.
    assert entry.mcp_server.oauth_scopes is None
    assert (
        entry.mcp_server.documentation_url
        == "https://developer.ro.am/docs/integrations/mcp"
    )


# Every tool in Roam's MCP Tool Reference on 2026-12-14. The server lists more
# tools than the reference does; the map leaves those out, so they ask first.
ROAM_READ_TOOLS = [
    "calendar_list",
    "chat_history",
    "chat_list",
    "chat_search",
    "create_chat_link",
    "folder_contents",
    "folder_info",
    "folder_list",
    "folder_members",
    "get_me",
    "group_info",
    "group_list",
    "lobby_booking_list",
    "lobby_list",
    "magicast_info",
    "magicast_list",
    "meeting_info",
    "meeting_link_info",
    "meeting_list",
    "meeting_participants",
    "meeting_prompt",
    "meeting_search",
    "meeting_transcript",
    "onair_attendance_list",
    "onair_event_info",
    "onair_event_list",
    "onair_guest_info",
    "onair_guest_list",
    "reaction_list",
    "resolve_chat_link",
    "search",
    "token_info",
    "user_info",
    "user_list",
    "user_status_bubble_get",
]
ROAM_CHANGE_TOOLS = [
    "folder_create",
    "folder_rename",
    "group_join",
    "meeting_link_create",
    "meeting_link_update",
    "reaction_add",
    "reaction_remove",
    "user_status_bubble_clear",
    "user_status_bubble_set",
    "webhook_unsubscribe",
]
# Messages, invitations and On-Air event pages reach other people. Share links,
# folder changes and webhook subscriptions give or take away access to Roam
# data, and Roam's reference marks most of the folder changes destructive.
ROAM_IRREVERSIBLE_TOOLS = [
    "calendar_event_create",
    "chat_delete",
    "chat_post",
    "chat_update",
    "folder_add_contents",
    "folder_add_members",
    "folder_delete",
    "folder_remove_contents",
    "folder_remove_members",
    "magicast_share_link",
    "meeting_share_link",
    "onair_event_cancel",
    "onair_event_create",
    "onair_event_update",
    "onair_guest_add",
    "onair_guest_remove",
    "onair_guest_update",
    "webhook_subscribe",
]


def test_roam_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_roam"]
    assert sorted(effects.read) == ROAM_READ_TOOLS
    assert sorted(effects.external) == ROAM_CHANGE_TOOLS
    assert sorted(effects.irreversible) == ROAM_IRREVERSIBLE_TOOLS


@pytest.mark.parametrize(
    "tool, effect",
    [
        ("meeting_transcript", "read"),
        ("folder_rename", "external"),
        ("chat_post", "irreversible"),
        ("meeting_share_link", "irreversible"),
        # Listed by the server but not in the reference, so it asks first.
        ("agents_sessions_start", None),
    ],
)
def test_a_roam_tool_takes_its_effect_from_roams_map(tool, effect):
    assert mcp_tool_effect(ROAM_URL, tool) == effect
