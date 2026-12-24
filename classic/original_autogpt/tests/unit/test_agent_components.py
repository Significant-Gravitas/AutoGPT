import pytest
from autogpt.agents.agent import Agent


def test_web_pages_are_read_with_the_configured_fast_llm(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("FAST_LLM", "gpt-5.2")
    agent: Agent = request.getfixturevalue("agent")

    assert agent.web_browser.config.llm_name == "gpt-5.2"
