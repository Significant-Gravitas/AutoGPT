"""The notice a follow-up Local PC message carries when its folders changed."""

from backend.copilot.local_executor import (
    build_folder_update_notice,
    build_local_pc_env_context,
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


def test_a_query_built_anew_names_the_folders_again():
    notice = build_folder_update_notice(["/work/f2"], ["/work/f2"], force=True)
    assert "additional_folder: /work/f2" in notice
    # A chat that has only its first folder has nothing to be told.
    assert build_folder_update_notice([], [], force=True) == ""


def test_a_folder_name_with_markup_is_escaped():
    root = "/work/<a&b>"
    notice = build_folder_update_notice([root], [])
    assert "&lt;a&amp;b&gt;" in notice
    assert "</folder_update>" in notice and notice.count("<folder_update>") == 1
    env = build_local_pc_env_context(
        platform="linux", arch="x86_64", allowed_root="/work/one", extra_roots=[root]
    )
    assert "additional_folder: /work/&lt;a&amp;b&gt;" in env
