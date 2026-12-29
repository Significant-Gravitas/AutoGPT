---
description: Blocks for finding an Asana workspace's projects and their sections, and for moving a task between sections.
layout:
  description:
    visible: false
---

# Asana Projects
<!-- MANUAL: file_description -->
Blocks for finding an Asana workspace's projects and their sections, and for moving a task between sections.
<!-- END MANUAL -->

## Asana List Projects

### What it is
List the projects in an Asana workspace, with their IDs.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /workspaces/{workspace_gid}/projects`](https://developers.asana.com/reference/getprojectsforworkspace) with `archived=false` unless archived projects are asked for, following `next_page` until the limit is reached.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| workspace_id | Workspace ID, from List Asana Workspaces | str | Yes |
| include_archived | Include archived projects | bool | No |
| limit | Most projects to return (1-500) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| projects | The workspace's projects | List[AsanaProject] |

### Possible use case
<!-- MANUAL: use_case -->
Find the project ID that Create Asana Task or List Asana Tasks needs, by the project's name.
<!-- END MANUAL -->

---

## Asana List Sections

### What it is
List the sections of an Asana project: the columns of its board or the headings of its list.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`GET /projects/{project_gid}/sections`](https://developers.asana.com/reference/getsectionsforproject) and returns the first 200 sections in the project's order.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| project_id | The project's ID | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| sections | The project's sections, in order | List[AsanaSection] |

### Possible use case
<!-- MANUAL: use_case -->
Find the ID of a board column, such as "Doing", before moving a task into it.
<!-- END MANUAL -->

---

## Asana Move Task To Section

### What it is
Move an Asana task to another section of its project, such as another column of a board. It goes to the top of that section. Given a section of another project, Asana adds the task to that project too and keeps it in its own.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`POST /sections/{section_gid}/addTask`](https://developers.asana.com/reference/addtaskforsection), which removes the task from the project's other sections and puts it at the top of this one.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The task to move | str | Yes |
| section_id | The section to move it to, from List Asana Sections | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| task_id | The task that moved | str |
| section_id | The section it is in now | str |

### Possible use case
<!-- MANUAL: use_case -->
Move a task to "Blocked" when a check finds it waiting on something, or to "Done" when its work is finished.
<!-- END MANUAL -->

---
