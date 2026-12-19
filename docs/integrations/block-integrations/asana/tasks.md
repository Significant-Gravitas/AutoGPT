---
description: Blocks for creating, reading, updating and completing Asana tasks and subtasks.
layout:
  description:
    visible: false
---

# Asana Tasks
<!-- MANUAL: file_description -->
Blocks for creating, reading, updating and completing Asana tasks and subtasks.
<!-- END MANUAL -->

## Asana Complete Task

### What it is
Mark an Asana task complete, or reopen a completed one.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`PUT /tasks/{task_gid}`](https://developers.asana.com/reference/updatetask) with `completed` set to true, or false to reopen the task.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The task's ID | str | Yes |
| completed | Mark the task done; turn off to reopen it | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| task | The task as it is now | AsanaTask |

### Possible use case
<!-- MANUAL: use_case -->
Close a task once a workflow has done what it asked, such as sending the email it describes.
<!-- END MANUAL -->

---

## Asana Create Subtask

### What it is
Create a subtask under an Asana task, with a title, description, assignee and due date.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`POST /tasks/{task_gid}/subtasks`](https://developers.asana.com/reference/createsubtaskfortask). The request is sent once and not retried, so a slow reply cannot create the subtask twice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| parent_task_id | The task to add it under | str | Yes |
| name | The subtask's title | str | Yes |
| notes | The subtask's description | str | No |
| assignee | Who does it: 'me', an email address, or a user ID from List Asana Users | str | No |
| due_on | The date the subtask is due | str (date) | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| subtask_id | The new subtask's ID | str |
| subtask | The created subtask | AsanaTask |

### Possible use case
<!-- MANUAL: use_case -->
Break a task into steps, such as one subtask per supplier to chase.
<!-- END MANUAL -->

---

## Asana Create Task

### What it is
Create an Asana task with a title, description, assignee and due date, in a project (and section) or in a workspace. A task in no project is private to you and its assignee.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`POST /tasks`](https://developers.asana.com/reference/createtask) with the task in the given project, or in the workspace when no project is given. When a section is given it then calls [`POST /sections/{section_gid}/addTask`](https://developers.asana.com/reference/addtaskforsection); if that fails, the block still outputs the new task, then fails with an error naming it, because running it again would make a second task. The create is sent once and not retried, so a slow reply cannot create the task twice. The assignee can be `me`, an email address or a user ID.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | The task's title | str | Yes |
| notes | The task's description | str | No |
| project_id | Project to add the task to, from List Asana Projects | str | No |
| section_id | Section of that project to put the task in | str | No |
| workspace_id | Workspace for a task in no project, from List Asana Workspaces | str | No |
| assignee | Who does it: 'me', an email address, or a user ID from List Asana Users | str | No |
| due_on | The date the task is due | str (date) | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| task_id | The new task's ID | str |
| task | The created task | AsanaTask |
| url | Link to the task in Asana | str |

### Possible use case
<!-- MANUAL: use_case -->
Turn a request from chat or email into an Asana task with an owner and a due date.
<!-- END MANUAL -->

---

## Asana Get Task

### What it is
Get an Asana task: its title, description, assignee, due date, projects, parent and whether it is done.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /tasks/{task_gid}`](https://developers.asana.com/reference/gettask) for the task's title, description, assignee, due date, projects, parent, completion and link.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The task's ID | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| task | The task | AsanaTask |

### Possible use case
<!-- MANUAL: use_case -->
Read a task's details before deciding what to do with it.
<!-- END MANUAL -->

---

## Asana Update Task

### What it is
Update an Asana task's title, description, assignee or due date, leaving the fields you leave blank as they are.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`PUT /tasks/{task_gid}`](https://developers.asana.com/reference/updatetask) with only the fields that were given, so blank fields keep their value. Unassign and clear-due-date send `null` for that field.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The task's ID | str | Yes |
| name | New title; blank keeps it | str | No |
| notes | New description; blank keeps it | str | No |
| assignee | Who does it: 'me', an email address, or a user ID from List Asana Users; blank keeps it | str | No |
| due_on | New due date; blank keeps it | str (date) | No |
| unassign | Remove the assignee | bool | No |
| clear_due_date | Remove the due date, and the start date if the task has one | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| task | The task as it is now | AsanaTask |

### Possible use case
<!-- MANUAL: use_case -->
Reassign a task, or push its due date back when a dependency slips.
<!-- END MANUAL -->

---
