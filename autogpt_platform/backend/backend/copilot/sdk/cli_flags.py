"""The settings every Claude Code CLI the platform starts for a tenant runs with."""


def hardened_cli_flags(*, experimental_betas: bool = False) -> dict[str, str]:
    """Environment settings that keep a tenant's CLI to its own turn.

    The copilot (``build_sdk_env``) and the orchestrator block's SDK mode both
    start the CLI with these:

    - no ``CLAUDE.md`` files read from the workspace or the host, and no
      auto-memory written;
    - no nonessential traffic, which also keeps built-ins such as DesignSync
      and PushNotification off;
    - unless *experimental_betas*, no experimental beta headers. OpenRouter
      refuses the ``context-management`` one, and with them on the CLI hides
      MCP tools behind its ToolSearch.
    """
    flags = {
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if not experimental_betas:
        flags["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    return flags
