# AutoGPT Classic

AutoGPT Classic was an experimental project to demonstrate autonomous GPT-4 operation. It was designed to make GPT-4 independently operate and chain together tasks to achieve more complex goals.

## Project Status

**This project is unsupported, and dependencies will not be updated.** It was an experiment that has concluded its initial research phase. If you want to use AutoGPT, you should use the [AutoGPT Platform](../autogpt_platform/).

For those interested in autonomous AI agents, we recommend exploring more actively maintained alternatives or referring to this codebase for educational purposes only.

## Overview

AutoGPT Classic was one of the first implementations of autonomous AI agents - AI systems that can independently:
- Break down complex goals into smaller tasks
- Execute those tasks using available tools and APIs
- Learn from the results and adjust its approach
- Chain multiple actions together to achieve an objective

## Structure

```
classic/
├── pyproject.toml          # Single consolidated uv project
├── uv.lock                 # Single lock file
├── forge/                  # Core autonomous agent framework
├── original_autogpt/       # Original implementation
└── direct_benchmark/       # Benchmark harness + challenge definitions
```

## Getting Started

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets a suitable Python (3.12 or 3.13) if you don't have one

### Installation

```bash
# Clone the repository
git clone https://github.com/Significant-Gravitas/AutoGPT.git
cd classic

# Install everything
uv sync
```

### Configuration

Configuration uses a layered system:

1. **Environment variables** (`.env` file)
2. **Workspace settings** (`.autogpt/autogpt.yaml`)
3. **Agent settings** (`.autogpt/agents/{id}/permissions.yaml`)

Copy the example environment file and add your API keys:

```bash
cp original_autogpt/.env.template .env
```

Key environment variables:
```bash
# Required
OPENAI_API_KEY=sk-...

# Optional LLM settings
SMART_LLM=gpt-6.2-sol               # Model for complex reasoning
FAST_LLM=gpt-6-luna                 # Model for simple tasks

# Optional search providers
TAVILY_API_KEY=tvly-...
SERPER_API_KEY=...

# Optional infrastructure
LOG_LEVEL=DEBUG
PORT=8000
FILE_STORAGE_BACKEND=local          # local, s3, or gcs
```

### Running

All commands run from the `classic/` directory:

```bash
# Run forge agent
uv run python -m forge

# Run autogpt CLI
uv run autogpt

# Run autogpt in a code editor, over the Agent Client Protocol (the editor starts this)
uv run autogpt acp
```

The Forge agent runs on `http://localhost:8000` by default.

### Benchmarking

```bash
uv run direct-benchmark run
```

### Testing

```bash
uv run pytest                        # All tests
uv run pytest forge/tests/           # Forge tests only
uv run pytest original_autogpt/tests/ # AutoGPT tests only
```

## Workspaces

Agents operate within a **workspace** directory that contains all agent data and files:

```
{workspace}/
├── .autogpt/
│   ├── autogpt.yaml              # Workspace-level permissions
│   └── agents/
│       └── AutoGPT-{agent_id}/
│           ├── state.json        # Agent profile, directives, history
│           ├── permissions.yaml  # Agent-specific permissions
│           └── workspace/        # Agent's sandboxed working directory
```

- The workspace defaults to the current working directory
- Multiple agents can coexist in the same workspace
- Agent file access is sandboxed to their `workspace/` subdirectory
- State persists across sessions via `state.json`

## Permissions

AutoGPT uses a **layered permission system** with pattern matching:

### Permission Files

| File | Scope | Location |
|------|-------|----------|
| `autogpt.yaml` | All agents in workspace | `.autogpt/autogpt.yaml` |
| `permissions.yaml` | Single agent | `.autogpt/agents/{id}/permissions.yaml` |

`autogpt acp` keeps both in `~/.autogpt/acp`, and only follows the deny list in the workspace's own `autogpt.yaml`.

Two rules for the commands that work with files don't depend on these settings:

- The agent can't use the settings files themselves, or the history of agents in `.autogpt/agents`. Lists, searches, copies and archives of a folder leave them out.
- If a command that can change something gets a path in a `.git` folder, it needs a permission that names `.git`, or only that file. Otherwise, it asks each time. This includes existing folders of this kind with other names. A copy of a folder with one in it leaves that out, and an archive with one can't be extracted.

Shell commands, Python code and Git itself are not limited to that. So allow them in general only if the agent may do anything.

### Permission Format

```yaml
permissions:
  allow:
    - read_file({workspace}/**)   # Read any file in workspace
    - write_file({workspace}/**)  # Write any file in workspace
    - web_search(**)              # All web searches
    - finish(*)                   # Stop when the task is done
  deny:
    - read_file(**.env)           # Block .env files
    - execute_shell(sudo:**)      # Block sudo commands
```

### Check Order (First Match Wins)

1. Agent deny → Block
2. Workspace deny → Block
3. Agent allow → Allow
4. Workspace allow → Allow
5. Prompt user → Interactive approval

### Interactive Approval

When prompted, users can approve commands with different scopes:
- **Once** - Allow this one time only
- **Agent** - Always allow for this agent
- **Workspace** - Always allow for all agents
- **Deny** - Block this command. If the agent called several at once, the others still run, unless you add a comment

### Default Security

Denied by default:
- Sensitive files (`.env`, `.key`, `.pem`)
- Destructive commands (`rm -rf`, `sudo`)
- Operations outside the workspace

## Security Notice

This codebase has **known vulnerabilities** and issues with its dependencies. It will not be updated to new dependencies. Use for educational purposes only.

## License

This project segment is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

## Documentation

Please refer to the [documentation](https://agpt.co/docs/classic) for more detailed information about the project's architecture and concepts.
