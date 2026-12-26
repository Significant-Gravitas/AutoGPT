"""The notice a follow-up Local PC message carries when its folders changed."""

from backend.copilot.local_executor import (
    build_folder_update_notice,
    build_local_pc_env_context,
    folders_to_name,
    named_unreachable,
)


def test_an_unchanged_folder_list_adds_no_notice():
    assert build_folder_update_notice(["/work/f2"], ["/work/f2"]) == ""
    assert build_folder_update_notice([], []) == ""


def test_an_added_folder_is_named_in_the_notice():
    notice = build_folder_update_notice(["/work/f2"], [])
    assert notice.startswith("<folder_update>")
    assert "additional_folder: /work/f2" in notice


def test_a_removed_folder_drops_out_of_the_notice():
    notice = build_folder_update_notice([], ["/work/f2"])
    assert "additional_folder" not in notice.split("\n", 2)[2]
    assert "(no additional folders)" in notice


def test_a_folder_that_cannot_be_reached_is_told_as_that_and_not_as_removed():
    both = folders_to_name(["/work/f1", "/work/f2"], [])
    one_away = folders_to_name(["/work/f1"], ["/work/f2"])

    notice = build_folder_update_notice(one_away, both)
    assert "additional_folder: /work/f1" in notice
    assert "unreachable_folder: /work/f2 (still one of this chat's folders" in notice
    # Told once, and again when it is back or removed.
    assert build_folder_update_notice(one_away, one_away) == ""
    assert named_unreachable(one_away) == {"/work/f2"}
    assert named_unreachable(both) == set()
    back = build_folder_update_notice(both, one_away)
    assert "additional_folder: /work/f2" in back and "unreachable" not in back
    removed = build_folder_update_notice(["/work/f1"], one_away)
    assert removed and "/work/f2" not in removed


def test_a_query_built_anew_names_the_folders_again():
    notice = build_folder_update_notice(["/work/f2"], ["/work/f2"], force=True)
    assert "additional_folder: /work/f2" in notice
    # The history built anew still names one that is gone.
    assert "(no additional folders)" in build_folder_update_notice([], [], force=True)
    # A chat that has only ever had its first folder has nothing to be told.
    assert build_folder_update_notice([], None, force=True) == ""


def test_a_folder_name_with_markup_is_escaped():
    root = "/work/<a&b>"
    notice = build_folder_update_notice([root], [])
    assert "&lt;a&amp;b&gt;" in notice
    assert "</folder_update>" in notice and notice.count("<folder_update>") == 1
    env = build_local_pc_env_context(
        platform="linux", arch="x86_64", allowed_root="/work/one", folders=[root]
    )
    assert "additional_folder: /work/&lt;a&amp;b&gt;" in env
