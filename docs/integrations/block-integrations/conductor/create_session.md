---
description: Start a new agent session in an existing Conductor workspace, optionally with a first prompt, and optionally wait for the reply.
layout:
  description:
    visible: false
---

# Conductor Create Session
<!-- MANUAL: file_description -->
Starts a new agent session (chat) in an existing Conductor workspace, optionally with a first prompt, and optionally waits for the reply. Requires your own Conductor API key, created at [app.conductor.build/users/api-keys](https://app.conductor.build/users/api-keys) and added through AutoGPT’s credentials UI. Select that credential for each Conductor block; no server-wide default key is used.
<!-- END MANUAL -->

[Conductor on AutoGPT](https://agpt.co/integrations/conductor/)

## Conductor Create Session

### What it is
Start a new agent session (chat) in an existing Conductor workspace, optionally with a first prompt, and optionally wait for the agent's reply. Coding agents typically run 5-30 minutes: prefer a single wait with a large timeout_seconds (max 7200) over repeated short polls or scheduled follow-ups. When timed_out is true the agent is still working; keep waiting with Conductor Get Session (wait_until_idle=true, after=next_after, prompt_message_id=the prompt's message id) rather than scheduling a check. In AutoPilot chat each wait returns within 270s; continue it the same way.

### How it works
<!-- MANUAL: how_it_works -->
The block posts to `POST /v0/sessions` with `workspaceId`, `agent` and any non-blank `model`, `effort`, `name` or `message`. When `message` is given the returned `initial_message_id` identifies the prompt and `next_after` is the prompt's transcript row ID to pass as `after` to Get Session (the receipt itself while the prompt is still queued, which Get Session also accepts); with `wait_for_reply` the block waits the same way as Send Message: it reads the transcript and then the session status on every poll (a wall-clock bound of `timeout_seconds`, reported through `timed_out`), correlates the rows with the prompt's turn, treats the session as done only once it is idle after the turn progressed past its startup events, and returns the visible agent text joined into `reply` and the kept-row `message_count` (`truncated` is set when the turn exceeded the 1000 rows kept or its start was older than the rows read). The raw rows are only returned, in `messages`, when `include_messages` is on. `timeout_seconds` defaults to 30 minutes (max 7200) and `poll_interval_seconds` left at 0 scales with it; a coding agent turn commonly runs 5-30 minutes, so prefer one long wait over short polls or scheduled follow-ups. On `timed_out` pass `next_after` as `after`, with `initial_message_id` as `prompt_message_id`, to Get Session with `wait_until_idle` to keep waiting in one call.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| workspace_id | Workspace to add the session to | str | Yes |
| message | Initial prompt for the agent; leave empty for an idle session | str | No |
| agent | Agent to run | "claude" \| "codex" \| "cursor" \| "acp" | No |
| model | Model id such as fable-5-1, opus-5-5-1m, sonnet-5-1m, gpt-6-astra or auto. Leave empty for Conductor's default. | str | No |
| effort | Reasoning effort; leave empty for the default | "" \| "none" \| "low" \| "medium" \| "high" \| "xhigh" \| "max" \| "ultra" | No |
| fast_mode | Enable fast mode | bool | No |
| name | Session name | str | No |
| wait_for_reply | After sending the initial prompt, wait until the agent is idle and return its reply. Coding agents typically run 5-30 minutes: prefer a single wait with a large timeout_seconds (max 7200) over repeated short polls or scheduled follow-ups. When timed_out is true the agent is still working; keep waiting with Conductor Get Session (wait_until_idle=true, after=next_after, prompt_message_id=the prompt's message id) rather than scheduling a check. In AutoPilot chat each wait returns within 270s; continue it the same way. | bool | No |
| timeout_seconds | How long to wait, in seconds (max 7200). Coding agents typically run 5-30 minutes: prefer a single wait with a large timeout_seconds (max 7200) over repeated short polls or scheduled follow-ups. When timed_out is true the agent is still working; keep waiting with Conductor Get Session (wait_until_idle=true, after=next_after, prompt_message_id=the prompt's message id) rather than scheduling a check. In AutoPilot chat each wait returns within 270s; continue it the same way. | int | No |
| poll_interval_seconds | Seconds between status checks while waiting; 0 scales it with timeout_seconds (10-60s) | int | No |
| include_messages | Also return the raw transcript rows of the turn in messages. Off by default: a long turn is hundreds of kilobytes, while reply, session_status and next_after cover the usual needs | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| session_id | ID of the new session | str |
| deep_link | Link that opens the session | str |
| initial_message_id | ID of the initial prompt message, empty when none was sent | str |
| next_after | Transcript row ID of the prompt's row; pass it as `after` to Get Session to read the agent's turn. Falls back to initial_message_id while the prompt has no row yet, which Get Session also accepts. When timed_out is true, pass it as after to Get Session with wait_until_idle=true and the prompt's message id as prompt_message_id to keep waiting for the reply. | str |
| session_status | idle, working or error once waiting finished | str |
| reply | Text the agent produced in response | str |
| message_count | Number of transcript rows of the turn that were kept | int |
| messages | Raw transcript rows of the turn, oldest first; only emitted when include_messages is on | List[Dict[str, Any]] |
| timed_out | True when the wait ended before the agent went idle | bool |
| truncated | True when the turn produced more rows than are kept; the newest ones were kept and reply may be incomplete | bool |
| error_message | Session error, if any | str |

### Possible use case
<!-- MANUAL: use_case -->
**Second opinion**: Open a Codex session in a workspace where Claude already worked and ask it to review the diff.

**Split work**: Start one session per sub-task in the same workspace so they share the checkout.

**Kick off and wait**: Start the session with `wait_for_reply` on and a `timeout_seconds` sized to the task; if it times out, continue with Get Session (`wait_until_idle`, `after` = `next_after`, `prompt_message_id` = `initial_message_id`) rather than scheduling a check.
<!-- END MANUAL -->

---
