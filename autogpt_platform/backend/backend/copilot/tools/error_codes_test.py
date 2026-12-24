from backend.copilot.tools.error_codes import declared_error_codes


def test_a_code_counts_in_every_form_a_tool_writes_it_in():
    codes = declared_error_codes()

    assert {"tool_disabled", "missing_url"} <= codes
    assert {"page_refused", "navigation_failed"} <= codes  # "a" if x else "b"
    assert "chat_platform_post_failed" in codes  # x or "a"
    assert "agent_search_failed" in codes  # Miss(error=...), only there
