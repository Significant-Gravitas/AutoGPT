---
description: Blocks for listing and searching Asana tasks and subtasks.
layout:
  description:
    visible: false
---

# Asana Task Lists
<!-- MANUAL: file_description -->
Blocks for listing and searching Asana tasks and subtasks.
<!-- END MANUAL -->

## Asana List Subtasks

### What it is
List the subtasks of an Asana task, done or not.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /tasks/{task_gid}/subtasks`](https://developers.asana.com/reference/getsubtasksfortask), following `next_page` until the limit is reached.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The parent task's ID | str | Yes |
| limit | Most subtasks to return (1-500) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| subtasks | The task's subtasks | List[AsanaTask] |

### Possible use case
<!-- MANUAL: use_case -->
Check which steps of a larger task are still open.
<!-- END MANUAL -->

---

## Asana List Tasks

### What it is
List the open tasks in an Asana project or section, or the tasks assigned to someone in a workspace. Works on every Asana plan.

### How it works
<!-- MANUAL: how_it_works -->
Reads [`GET /sections/{section_gid}/tasks`](https://developers.asana.com/reference/gettasksforsection) when a section is given, else [`GET /projects/{project_gid}/tasks`](https://developers.asana.com/reference/gettasksforproject), else [`GET /tasks`](https://developers.asana.com/reference/gettasks) with an assignee and a workspace. An assignee given with a section or project is refused, because those lists can't be filtered by assignee; Search Tasks can do that. Unless completed tasks are asked for, it passes `completed_since=now`, which leaves only open tasks, and drops any task Asana still marks completed: Asana can return a task completed in the last second.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| project_id | List this project's tasks | str | No |
| section_id | List this section's tasks instead | str | No |
| assignee | Or list this person's tasks: 'me' or a user ID | str | No |
| workspace_id | The workspace, when listing a person's tasks | str | No |
| include_completed | Include completed tasks | bool | No |
| limit | Most tasks to return (1-500) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tasks | The tasks | List[AsanaTask] |

### Possible use case
<!-- MANUAL: use_case -->
Read a project's open tasks each morning to build a status summary, or list what is assigned to you.
<!-- END MANUAL -->

---

## Asana Search Tasks

### What it is
Search an Asana workspace's tasks by text, assignee, project or section. Asana allows search on paid plans only.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /workspaces/{workspace_gid}/tasks/search`](https://developers.asana.com/reference/searchtasksforworkspace) with the filters that were given (`text`, `assignee.any`, `projects.any`, `sections.any`, and `completed=false` unless completed tasks are asked for). A section drops the project filter, because Asana answers both with the project's tasks as well as the section's. Asana offers search only to premium users, in a premium workspace or a premium team inside one that is not, and answers anyone else with 402, which the block reports as needing a paid plan. Search returns one page of up to 100 tasks, and a newly changed task can take up to a minute to show up.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| workspace_id | Workspace to search, from List Asana Workspaces | str | Yes |
| text | Words to find in task titles and descriptions | str | No |
| assignee | Only tasks assigned to this person: 'me' or a user ID | str | No |
| project_id | Only tasks in this project | str | No |
| section_id | Only tasks in this section | str | No |
| include_completed | Include completed tasks | bool | No |
| sort_by | What to order the results by, latest first | "modified_at" \| "due_date" \| "created_at" \| "completed_at" \| "relevance" | No |
| limit | Most tasks to return (1-100) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tasks | Matching tasks | List[AsanaTask] |

### Possible use case
<!-- MANUAL: use_case -->
Find up to 100 open tasks that mention a supplier or a customer across all projects.
<!-- END MANUAL -->

---
