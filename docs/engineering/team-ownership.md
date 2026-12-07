# Team ownership

A team, or an organization itself, can own things. A person's departure,
or the erasure of their account, never takes away what their team owns.

Stage 1 covers workflows and their library entries. Schedules, triggers,
runs and connections follow, then experts, chats and files (see "Not yet"
below).

## Model

Two separate questions:

- **Where a row lives**, its placement: `organizationId` and `teamId`.
  `teamId` null is the org's home. Placement decides who sees a row
  (`visibility_filter`).
- **Who owns it**, its `ownerType`:

| `ownerType` | Owner | `userId` | Placement |
| --- | --- | --- | --- |
| `USER` | the person in `userId` | set | anywhere |
| `TEAM` | the team in `teamId` | null | in that team |
| `ORG` | the organization | null | in the org's home |

A database check keeps owner and placement consistent:
`AgentGraph_owner_matches_placement` and `LibraryAgent_owner_matches_placement`.

Because a team's or org's row has no `userId`, it never cascades with an
account. `AgentGraph.createdByUserId` records who saved each version. It is
kept when that person leaves and set to null when their account is erased.

## Who may do what

On a team's or organization's row, `backend/data/ownership.py` decides
(`shared_role_refusal`), using the existing role matrix:

| Action | Org's row (role in the org) | Team's row (role in the team) |
| --- | --- | --- |
| view, save a version, activate | `VIEW_RESOURCES` / `CREATE_RESOURCES` | `VIEW_AGENTS` / `CREATE_AGENTS` |
| run | `EXECUTE_RESOURCES` | `EXECUTE_AGENTS` |
| delete, take out of the library | `DELETE_RESOURCES` (owner, admins) | `DELETE_AGENTS` (team admins) |

On a team's row, the org's owner and admins may act without joining the team.
Billing-only roles get nothing. Archived teams and deleted orgs grant nothing.
Someone outside the org or team gets "not found", as their reads do.

## Defaults

- New work in a team organization belongs to its team, or to the org for work
  saved in the org's home (`owner_type_for_new_row`). This is the shared-drive
  model.
- A personal organization's work stays its person's.
- Existing rows stay person-owned until their owner moves them to the team:
  `POST /api/graphs/{graph_id}/give-to-team`. That moves every version, the
  sub-workflows it runs that the same person owns there, and their library
  entries, out of any folder. The move is audit-logged as
  `GRAPH_GIVEN_TO_TEAM`.

## Workflows

- **Saving.** A version of a team's workflow is saved by any member with the
  edit role. Before team ownership, such a save made a personal copy (a fork).
  Versions keep the first version's owner.
- **Running.** A member's run uses the team's library entry. A sub-workflow
  named by a team's workflow must be the same team's, or published.
  It is never the runner's own.
- **Library.** A team's workflow has one library entry where it lives, owned
  like the workflow. It sits in no folder, because folders are a person's.
  The API reports each entry's `owner_type`.
- **Builder chat.** Each member keeps their own chat with Otto in the builder.
  A person's entry points at their chat (`settings.builder_chat_session_id`);
  the team's entry points at no one's, so a member's newest builder chat for
  the workflow is found among their own chats.
- **Favourite and archive** are the entry's, so one member's choice shows for
  the whole team. Whether they should be each person's is still open.
- **Deleting.** It refuses while another member's presets or schedules still
  drive the workflow. It also refuses while another organization, a store
  listing or a grant uses it. Members' runs, presets and entries in its own
  organization go with it.
- **Erasure.** Erasing someone who is the only member of a team org deletes
  that org's team- and org-owned workflows with the org.

## Not yet

- Team-owned schedules, triggers and webhooks. Today a member's schedule on a
  team workflow is still theirs, so it stops when they leave.
- Team and organization connections. `IntegrationCredential` already stores
  `ownerType` TEAM and ORG, but `scoped_credentials.py` has no caller. A
  member's run uses the member's own connections.
- Publishing a team's workflow to the marketplace. Submission looks the
  workflow up by its person.
- OWNER-mode grants, which have no person's credentials to run on.
- Experts, chats, files and folders.
