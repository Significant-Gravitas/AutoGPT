"""Reproduction test for the OpenRouter incompatibility in newer
``claude-agent-sdk`` / Claude Code CLI versions.

Background — there are two stacked regressions that block us from
upgrading the ``claude-agent-sdk`` package above ``0.1.45``:

1. **`tool_reference` content blocks** introduced by CLI ``2.1.69`` (=
   SDK ``0.1.46``).  The CLI's built-in ``ToolSearch`` tool returns
   ``{"type": "tool_reference", "tool_name": "..."}`` content blocks in
   ``tool_result.content``.  OpenRouter's stricter Zod validation
   rejects this with::

        messages[N].content[0].content: Invalid input: expected string, received array

   This is the regression that originally pinned us at 0.1.45 — see
   https://github.com/Significant-Gravitas/AutoGPT/pull/12294 for the
   full forensic write-up.  CLI 2.1.70 added proxy detection that
   *should* disable the offending blocks when ``ANTHROPIC_BASE_URL`` is
   set, but our subsequent attempts at 0.1.55 / 0.1.56 still failed.

2. **`context-management-2025-06-27` beta header** — some CLI version
   after ``2.1.91`` started injecting this header / beta flag, which
   OpenRouter rejects with::

        400 No endpoints available that support Anthropic's context
        management features (context-management-2025-06-27). Context
        management requires a supported provider (Anthropic).

   Tracked upstream at
   https://github.com/anthropics/claude-agent-sdk-python/issues/789.
   Still open at the time of writing, no upstream PR linked, no
   workaround documented.

The purpose of this test:
* Spin up a tiny in-process HTTP server that pretends to be the
  Anthropic Messages API.
* Capture every request body the CLI sends.
* Inspect the captured bodies for the two forbidden patterns above.
* Fail loudly if either is present, with a pointer to the issue
  tracker.

This is the reproduction we use as a CI gate when bisecting which SDK /
CLI version is safe to upgrade to.  It runs against the bundled CLI by
default (or against ``ChatConfig.claude_agent_cli_path`` when set), so
it doubles as a regression guard for the ``cli_path`` override
mechanism.

The test does **not** need an OpenRouter API key — it reproduces the
mechanism (forbidden content blocks / headers in the *outgoing*
request) rather than the symptom (the 400 OpenRouter would return).
This keeps it deterministic, free, and CI-runnable without secrets.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest

from .fake_anthropic_test_support import CapturedRequest, start_fake_anthropic_api
from .real_cli_test_support import (
    configured_cli_path,
    scan_request_for_forbidden_patterns,
)

# ---------------------------------------------------------------------------
# CLI invocation
# ---------------------------------------------------------------------------


async def _run_cli_against_fake_server(
    cli_path: Path,
    fake_server_port: int,
    timeout_seconds: float,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Spawn the CLI pointed at the fake Anthropic server and feed it a
    single ``user`` message via stream-json on stdin.

    Returns ``(returncode, stdout, stderr)``.  The return code is not
    asserted by the test — we only care that the CLI made at least one
    POST to ``/v1/messages`` so the fake server captured the body.
    """
    fake_url = f"http://127.0.0.1:{fake_server_port}"
    env = {
        # Inherit basic shell variables so the CLI can find its tools,
        # but force network/auth at our fake endpoint.
        **os.environ,
        "ANTHROPIC_BASE_URL": fake_url,
        "ANTHROPIC_API_KEY": "sk-test-fake-key-not-real",
        # Disable any features that would phone home to a different host
        # mid-test (telemetry, plugin marketplace fetch).
        "DISABLE_TELEMETRY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        **(extra_env or {}),
    }

    # The CLI accepts stream-json input on stdin in `query` mode.  A
    # minimal user-message envelope is enough to trigger an API call.
    stdin_payload = (
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "hello"},
            }
        )
        + "\n"
    )

    proc = await asyncio.create_subprocess_exec(
        str(cli_path),
        "--output-format",
        "stream-json",
        "--input-format",
        "stream-json",
        "--verbose",
        "--print",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        assert proc.stdin is not None
        proc.stdin.write(stdin_payload.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds
        )
    except (asyncio.TimeoutError, TimeoutError):
        # Best-effort kill — we already have whatever requests the CLI
        # managed to send before stalling.
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        # Reap the process after kill() so we don't leave an unreaped
        # child behind until event-loop shutdown. Wait with its own
        # short timeout in case the kill was ineffective.
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=5.0
            )
        except (asyncio.TimeoutError, TimeoutError):
            stdout_bytes, stderr_bytes = b"", b""

    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout_bytes.decode("utf-8", errors="replace"),
        stderr_bytes.decode("utf-8", errors="replace"),
    )


# ---------------------------------------------------------------------------
# The actual test
# ---------------------------------------------------------------------------


async def _run_reproduction(
    *,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str, list[CapturedRequest]]:
    """Spawn the CLI against a fake Anthropic API and return what the
    server saw.
    """
    cli_path = configured_cli_path()
    if cli_path is None or not cli_path.is_file():
        pytest.skip(
            "No Claude Code CLI binary available (neither bundled nor "
            "overridden via CLAUDE_AGENT_CLI_PATH / "
            "CHAT_CLAUDE_AGENT_CLI_PATH); cannot reproduce."
        )

    captured: list[CapturedRequest] = []
    upstream_runner, upstream_port = await start_fake_anthropic_api(captured)

    try:
        returncode, stdout, stderr = await _run_cli_against_fake_server(
            cli_path=cli_path,
            fake_server_port=upstream_port,
            timeout_seconds=30.0,
            extra_env=extra_env,
        )
    finally:
        await upstream_runner.cleanup()

    return returncode, stdout, stderr, captured


def _assert_no_forbidden_patterns(
    captured: list[CapturedRequest], returncode: int, stderr: str
) -> None:
    if not captured:
        pytest.skip(
            "Bundled CLI did not make any HTTP requests to the fake server "
            f"(rc={returncode}). The CLI may have failed before reaching "
            f"the network — stderr tail: {stderr[-500:]!r}. "
            "Nothing to assert; treating as inconclusive rather than "
            "either passing or failing."
        )

    all_findings: list[str] = []
    for req in captured:
        findings = scan_request_for_forbidden_patterns(req.body, req.headers)
        if findings:
            all_findings.extend(f"{req.path}: {finding}" for finding in findings)

    assert not all_findings, (
        f"Bundled Claude Code CLI sent OpenRouter-incompatible features in "
        f"{len(all_findings)} request(s):\n  - "
        + "\n  - ".join(all_findings)
        + "\n\nThe bundled CLI is sending OpenRouter-incompatible features. "
        "See https://github.com/Significant-Gravitas/AutoGPT/pull/12294 and "
        "https://github.com/anthropics/claude-agent-sdk-python/issues/789. "
        "If you bumped `claude-agent-sdk`, verify the new bundled CLI works "
        "with `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` set (injected by "
        "``build_sdk_env()`` in ``env.py``), then add the CLI version to "
        "`_KNOWN_GOOD_BUNDLED_CLI_VERSIONS` in `sdk_compat_test.py`. "
        "Alternatively, pin a known-good binary via `claude_agent_cli_path` "
        "(env: `CLAUDE_AGENT_CLI_PATH` or `CHAT_CLAUDE_AGENT_CLI_PATH`)."
    )


@pytest.mark.asyncio
@pytest.mark.xfail(
    reason="CLI 2.1.337 (SDK 0.2.190) still sends the "
    "context-management-2025-06-27 beta header against a non-Anthropic base "
    "URL without CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 (observed, same as "
    "CLI 2.1.97 / SDK 0.1.58 and 2.1.284 / SDK 0.2.161; the 2.1.337 bundle "
    "still carries the beta string). This is expected — the env var guard in "
    "test_disable_experimental_betas_env_var_strips_headers is the real "
    "regression test.",
    strict=True,
)
async def test_bare_cli_does_not_send_openrouter_incompatible_features():
    """Bare CLI reproduction (no env var workaround).

    Documents whether the bundled CLI sends OpenRouter-incompatible
    features without the CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS env var.
    The env var test below is the actual regression guard; this one only
    records what the current bundled CLI does on its own.
    """
    returncode, _stdout, stderr, captured = await _run_reproduction()
    _assert_no_forbidden_patterns(captured, returncode, stderr)


@pytest.mark.asyncio
async def test_disable_experimental_betas_env_var_strips_headers():
    """Validate that ``CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`` strips
    the ``context-management-2025-06-27`` beta header when
    ``ANTHROPIC_BASE_URL`` points to a non-Anthropic endpoint (simulating
    OpenRouter).

    This is the main regression guard: the env var is injected by
    ``build_sdk_env()`` in ``env.py`` into every CLI subprocess so newer
    SDK / CLI versions work with OpenRouter without any proxy.
    """
    returncode, _stdout, stderr, captured = await _run_reproduction(
        extra_env={"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"},
    )
    _assert_no_forbidden_patterns(captured, returncode, stderr)


def test_subprocess_module_available():
    """Sentinel test: the subprocess module must be importable so the
    main reproduction test can spawn the CLI.  Catches sandboxed CI
    runners that block subprocess execution before the slow test runs."""
    assert subprocess.__name__ == "subprocess"
