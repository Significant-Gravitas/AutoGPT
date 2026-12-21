---
description: Blocks for finding the Asana workspaces a connection can reach and the people in them.
layout:
  description:
    visible: false
---

# Asana Workspaces
<!-- MANUAL: file_description -->
Blocks for finding the Asana workspaces a connection can reach and the people in them.
<!-- END MANUAL -->

## Asana List Users

### What it is
List the people in an Asana workspace with their user IDs and emails, for choosing who a task is assigned to.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /workspaces/{workspace_gid}/users`](https://developers.asana.com/reference/getusersforworkspace), which returns up to 2,000 people alphabetically, and keeps the first `limit` of them.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| workspace_id | Workspace ID, from List Asana Workspaces | str | Yes |
| limit | Most people to return (1-2000) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| users | The workspace's people, alphabetically | List[AsanaUser] |

### Possible use case
<!-- MANUAL: use_case -->
Look up a teammate's user ID or email by name, to assign a task to them.
<!-- END MANUAL -->

---

## Asana List Workspaces

### What it is
List the Asana workspaces and organizations you belong to, with the IDs the other Asana blocks ask for.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /workspaces`](https://developers.asana.com/reference/getworkspaces) and returns each workspace or organization with its ID.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| workspaces | Workspaces and organizations | List[AsanaWorkspace] |

### Possible use case
<!-- MANUAL: use_case -->
Find the workspace ID that the project, user and search blocks ask for.
<!-- END MANUAL -->

---
