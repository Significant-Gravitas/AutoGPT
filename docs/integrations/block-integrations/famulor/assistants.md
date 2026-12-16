---
description: List the AI voice assistants in a Famulor workspace so a workflow can pick one to place calls with.
layout:
  description:
    visible: false
---

# Famulor Assistants
<!-- MANUAL: file_description -->
Blocks that read the AI voice assistants in your [Famulor](https://www.famulor.io) workspace. Use them to find the assistant ID the call blocks need.
<!-- END MANUAL -->

## Famulor List Assistants

### What it is
Lists the AI voice assistants in your Famulor workspace, so a workflow can pick one to start calls with

### How it works
<!-- MANUAL: how_it_works -->
Calls `GET /api/v1/assistants` on the Famulor REST API with your workspace API key as a Bearer token. The key decides the workspace, so there is nothing else to configure. Results are paged with `limit` (up to 200) and `offset`; `total` is the number of assistants in the workspace. Inactive assistants are included and flagged with `is_active: false`, because they cannot place calls.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| limit | Maximum number of assistants to return (1-200). | int | No |
| offset | Number of assistants to skip, for paging. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the request failed | str |
| assistants | Assistants on this page | List[FamulorAssistant] |
| assistant | Each assistant, one at a time | FamulorAssistant |
| total | Total number of assistants | int |

### Possible use case
<!-- MANUAL: use_case -->
**Appointment reminders**: An agent lists the workspace's assistants once, picks the one tagged `reminders`, and passes its ID to Make Call for every customer on the day's list.

**Active-assistant check**: Before a calling run, a workflow skips assistants with `is_active: false` and alerts the team instead of failing on every call.

**Assistant picker**: A chat agent shows the assistant names to the user and uses the chosen ID for the next call blocks.
<!-- END MANUAL -->

---
