"""The notice a follow-up Local PC message carries when its folders changed."""

from backend.copilot.local_executor import (
    build_folder_update_notice,
    build_local_pc_env_context,
    folder_roots_from_first_message,
)


def _first_message(*roots: str) -> str:
    env = build_local_pc_env_context(
        platform="darwin", arch="arm64", allowed_root="/work/one", extra_roots=roots
    )
    return f"<env_context>\n{env}\n</env_context>\n\nhello"


def test_an_unchanged_folder_list_adds_no_notice():
    assert build_folder_update_notice(_first_message("/work/f2"), ["/work/f2"]) == ""


def test_a_message_without_env_context_adds_no_notice():
    assert build_folder_update_notice("hello", ["/work/f2"]) == ""
    assert build_folder_update_notice(None, ["/work/f2"]) == ""
    assert folder_roots_from_first_message("hello") is None
    assert folder_roots_from_first_message(_first_message("/work/f2")) == ["/work/f2"]


def test_an_added_folder_is_named_in_the_notice():
    notice = build_folder_update_notice(_first_message(), ["/work/f2"])
    assert notice.startswith("<folder_update>")
    assert "additional_folder: /work/f2" in notice


def test_a_removed_folder_drops_out_of_the_notice():
    notice = build_folder_update_notice(_first_message("/work/f2"), [])
    assert "additional_folder" not in notice.split("\n", 2)[2]
    assert "(no additional folders)" in notice


def test_a_folder_name_with_markup_is_escaped_and_compared_unescaped():
    root = "/work/<a&b>"
    assert build_folder_update_notice(_first_message(root), [root]) == ""
    notice = build_folder_update_notice(_first_message(), [root])
    assert "&lt;a&amp;b&gt;" in notice
    assert "</folder_update>" in notice and notice.count("<folder_update>") == 1


def test_a_folder_that_could_not_be_reached_is_named_even_with_the_list_unchanged():
    notice = build_folder_update_notice(
        _first_message("/work/f2"), [], unavailable_roots=["/work/f2"]
    )
    assert "unavailable_folder: /work/f2" in notice
    assert notice.count("<folder_update>") == 1
    assert (
        build_folder_update_notice(_first_message("/work/f2"), ["/work/f2"], []) == ""
    )


def test_a_folder_that_is_reachable_again_gets_a_correcting_notice():
    notice = build_folder_update_notice(
        _first_message("/work/f2"),
        ["/work/f2"],
        [],
        last_reported_roots=[],
        last_reported_unavailable=["/work/f2"],
    )
    assert notice.startswith("<folder_update>")
    assert "additional_folder: /work/f2" in notice
    assert "unavailable_folder" not in notice


def test_a_rebuilt_query_keeps_the_current_folder_list():
    first = _first_message("/work/f2")
    assert (
        build_folder_update_notice(
            first, ["/work/f2"], [], last_reported_roots=["/work/f2"]
        )
        == ""
    )
    notice = build_folder_update_notice(
        first,
        ["/work/f2"],
        [],
        last_reported_roots=["/work/f2"],
        force=True,
    )
    assert notice.startswith("<folder_update>")
    assert "additional_folder: /work/f2" in notice
