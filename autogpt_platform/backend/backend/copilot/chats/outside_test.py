"""What an outside app's message keeps: the part of ``outside.py`` no route can
show, a field added to the message later."""

from backend.copilot.chats.models import OutgoingMessage
from backend.copilot.chats.outside import narrowed


class _WithASettingAddedLater(OutgoingMessage):
    """A message with a field added after the narrowing was written."""

    setting_added_later: bool = False


def test_an_apps_message_keeps_only_what_an_app_may_set() -> None:
    """The text, its files and folders and its retry key. Everything else is
    the person's to set in AutoGPT, a field added to the message later
    included."""
    sent = _WithASettingAddedLater(
        message="Plan my week",
        file_ids=["file-1"],
        folder_ids=["folder-1"],
        message_id="m-1",
        is_user_message=False,
        context={"https://example.com": "A page"},
        voice=True,
        model="advanced",
        expert_kickoff=True,
        autopilot_mode="unsupervised",
        setting_added_later=True,
    )

    assert narrowed(sent) == OutgoingMessage(
        message="Plan my week",
        file_ids=["file-1"],
        folder_ids=["folder-1"],
        message_id="m-1",
    )
