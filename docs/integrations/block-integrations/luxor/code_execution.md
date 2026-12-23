---
description: Run commands in isolated, ephemeral Luxor cloud sandboxes from an AutoGPT workflow.
layout:
  description:
    visible: false
---

# Luxor Code Execution
<!-- MANUAL: file_description -->

Run commands in isolated, ephemeral Luxor cloud sandboxes from an AutoGPT workflow. The Luxor Run Code block uses the `luxor-ai` Python SDK, pinned to version `1.14.0`. Connect a Luxor API key in AutoGPT before using this block.
<!-- END MANUAL -->

## Luxor Run Code

### What it is
Run a shell command in a fresh Luxor cloud sandbox. If cleanup fails, the sandbox expires at its lifetime limit.

### How it works
<!-- MANUAL: how_it_works -->
The block creates a fresh sandbox with inbound access, workspace storage defaults and tailnet access disabled. It waits for the sandbox to become ready and runs the command in the sandbox home directory by default. If you set a working directory, a login shell startup script may still change directories.

Each sandbox has a hard lifetime limit equal to the startup timeout, command timeout, and a 60-second cleanup margin. The block requests termination after success, command failure, timeout, or workflow cancellation. A completed command emits all result outputs even when its exit code is non-zero. A timeout emits only the `error` output, even if the command reports exit code zero. Commands that fail to start and sandbox or SDK failures also emit only `error`. A timeout error ends with the last 1,000 characters of any output the command printed before it was stopped.

Standard output and standard error share a 10 MiB limit. If their combined size exceeds the limit, the block stops the command and emits only an error. Command output is visible to the workflow, so avoid passing environment values that the command may print. See the [Luxor documentation](https://luxor.ai/docs) for API key and sandbox concepts.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| command | Shell command to run in a fresh Luxor sandbox | str | Yes |
| working_directory | Working directory (defaults to the sandbox home directory) | str | No |
| environment | Environment variables passed only to the command; avoid values the command may print | Dict[str, str] | No |
| timeout_seconds | Maximum command runtime in seconds | int | No |
| startup_timeout_seconds | Maximum time to wait for the sandbox to become ready | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| stdout | Command standard output | str |
| stderr | Command standard error | str |
| exit_code | Command exit code | int |
| duration_seconds | Command execution time in seconds | float |
| startup_time_seconds | Sandbox create-to-ready time in seconds | float |
| sandbox_id | ID of the ephemeral sandbox | str |

### Possible use case
<!-- MANUAL: use_case -->
**Isolated Script Execution**: Run generated or user-provided scripts without exposing the AutoGPT backend host.

**Dependency Validation**: Install a package and execute a smoke test in a disposable Linux environment.

**Build and Test Automation**: Clone a repository, run its checks, and return the logs to later workflow blocks.
<!-- END MANUAL -->

---
