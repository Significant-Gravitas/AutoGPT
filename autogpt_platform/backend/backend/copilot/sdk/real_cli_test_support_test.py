"""Pins the real-CLI test support: the forbidden-pattern scan and which CLI
binary a test runs. Fast unit tests, so a drift here shows up even where no
CLI is installed and the slow tests skip."""

from pathlib import Path

import pytest

from .real_cli_test_support import (
    bundled_cli_path,
    configured_cli_path,
    scan_request_for_forbidden_patterns,
)

_TOOL_REFERENCE = '{"type": "tool_reference", "tool_name": "find"}'


class TestScanRequestForForbiddenPatterns:
    def test_clean_body_returns_empty_findings(self):
        body = '{"model": "claude-opus-4.6", "messages": [{"role": "user", "content": "hi"}]}'
        assert scan_request_for_forbidden_patterns(body, {}) == []

    def test_detects_tool_reference_in_body(self):
        body = f'{{"messages": [{{"role": "user", "content": [{_TOOL_REFERENCE}]}}]}}'
        findings = scan_request_for_forbidden_patterns(body, {})
        assert len(findings) == 1
        assert "tool_reference" in findings[0]
        assert "PR #12294" in findings[0]

    def test_detects_context_management_in_body(self):
        body = '{"betas": ["context-management-2025-06-27"]}'
        findings = scan_request_for_forbidden_patterns(body, {})
        assert len(findings) == 1
        assert "context-management-2025-06-27" in findings[0]
        assert "#789" in findings[0]

    @pytest.mark.parametrize("name", ["anthropic-beta", "Anthropic-Beta"])
    def test_detects_context_management_in_the_beta_header(self, name: str):
        """Header names are case-insensitive, whoever normalises them."""
        findings = scan_request_for_forbidden_patterns(
            body_text="{}",
            headers={name: "context-management-2025-06-27, other"},
        )
        assert len(findings) == 1
        assert "anthropic-beta" in findings[0]

    def test_ignores_unrelated_header_values(self):
        findings = scan_request_for_forbidden_patterns(
            body_text="{}",
            headers={
                "authorization": "Bearer secret",
                "anthropic-beta": "fine-grained-tool-streaming-2025",
            },
        )
        assert findings == []

    def test_detects_both_patterns_in_a_stable_order(self):
        body = (
            '{"betas": ["context-management-2025-06-27"], '
            f'"messages": [{{"role": "user", "content": [{_TOOL_REFERENCE}]}}]}}'
        )
        findings = scan_request_for_forbidden_patterns(body, {})
        assert len(findings) == 2
        assert "tool_reference" in findings[0]
        assert "context-management-2025-06-27" in findings[1]

    def test_detects_compact_tool_reference_without_spaces(self):
        """A CLI emitting compact JSON must not slip past the scan."""
        body = '{"messages":[{"role":"user","content":[{"type":"tool_reference","tool_name":"find"}]}]}'
        findings = scan_request_for_forbidden_patterns(body, {})
        assert len(findings) == 1
        assert "tool_reference" in findings[0]

    def test_detects_tool_reference_in_a_body_that_is_not_json(self):
        body = 'garbage-prefix{"type"  :  "tool_reference"} trailing'
        findings = scan_request_for_forbidden_patterns(body, {})
        assert len(findings) == 1
        assert "tool_reference" in findings[0]


class TestCliPaths:
    @pytest.mark.parametrize(
        "name", ["CLAUDE_AGENT_CLI_PATH", "CHAT_CLAUDE_AGENT_CLI_PATH"]
    )
    def test_configured_honours_either_override_that_exists(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Both names ``ChatConfig.get_claude_agent_cli_path`` reads."""
        fake_cli = tmp_path / "fake-claude"
        fake_cli.write_text("#!/bin/sh\necho fake\n")
        for other in ("CLAUDE_AGENT_CLI_PATH", "CHAT_CLAUDE_AGENT_CLI_PATH"):
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(name, str(fake_cli))

        assert configured_cli_path() == fake_cli

    def test_the_chat_name_wins_when_both_are_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        chat_cli = tmp_path / "chat-claude"
        chat_cli.write_text("#!/bin/sh\necho chat\n")
        sdk_cli = tmp_path / "sdk-claude"
        sdk_cli.write_text("#!/bin/sh\necho sdk\n")
        monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", str(chat_cli))
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(sdk_cli))

        assert configured_cli_path() == chat_cli

    def test_configured_is_none_for_an_override_that_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("CHAT_CLAUDE_AGENT_CLI_PATH", raising=False)
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", "/nonexistent/path/to/claude")

        assert configured_cli_path() is None

    def test_configured_falls_back_to_the_bundled_cli(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("CLAUDE_AGENT_CLI_PATH", raising=False)
        monkeypatch.delenv("CHAT_CLAUDE_AGENT_CLI_PATH", raising=False)

        assert configured_cli_path() == bundled_cli_path()

    @pytest.mark.parametrize(
        "name", ["CLAUDE_AGENT_CLI_PATH", "CHAT_CLAUDE_AGENT_CLI_PATH"]
    )
    def test_bundled_ignores_the_overrides(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        fake_cli = tmp_path / "fake-claude"
        fake_cli.write_text("#!/bin/sh\necho fake\n")
        monkeypatch.setenv(name, str(fake_cli))

        bundled = bundled_cli_path()
        assert bundled != fake_cli
        assert bundled is None or bundled.is_file()
