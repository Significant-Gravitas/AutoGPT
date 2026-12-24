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
  (`visibility_filter`). Runs are narrower: a run is private to whoever
  started it, so a teammate who sees its workflow still can't list or open it.
  Only a run marked `TEAM` or `ORG` is read by everyone its placement lets see
  it (`backend/data/run_visibility.py`).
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
| share with another team, see or stop its shares | `DELETE_RESOURCES` (owner, admins) | `DELETE_AGENTS` (team admins) |

Someone in a team organization who isn't in the team may only look at its
rows (`team_access` in `autogpt_libs/auth/permissions.py`): the org's owner
and admins on any team, and on an open team anyone whose org role covers
workflows. They read a workflow as a shared copy (`reads_as_owner`), as
anyone outside its owners does. Everything else there takes joining the team,
and then their role in the team decides, the org's owner and admins included.
Two things follow their own rule: removing a connection (below), and
sharing (`backend/api/features/orgs/grant_access.py`). A person may share
their own workflow, and a team's admins may share the team's. The org's
owner and admins may share a workflow in the org's home, and one that lives
in a team only while they're an active member of that team, in a role there
that sees its workflows; their org role then lets them share it, so they
needn't be the team's admin, and the team sees who shares its work. Outside
the team they're told to join it first. Seeing a workflow's shares and
stopping one take no joining: the org's owner and admins may do both on any
workflow, as removing a connection does. Re-sharing counts as sharing. The
list of a workflow's shares says whether the caller may share it, as creating
a share decides, and if not, why: they must join the workflow's team (which
it names), or the team was deleted. A library entry in another team (a
marketplace add) never changes which team that is.
Personal organizations have no such view. A billing manager is a member like
any other here: the role adds billing and takes nothing away. Archived teams
and deleted orgs grant nothing. Someone outside the org or team gets "not
found", as their reads do.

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
- **Shared with another team.** A share opens the workflow to that team as a
  shared copy, in the version it was shared at or, if it follows the latest,
  the active one. "Can view" only opens it. "Can run" also runs it, in the
  team it was shared with, as the person running it and on connections they
  may use. The API lets them schedule it too; the builder offers only Run.
  Neither lets them change it. The builder offers no Duplicate, whose route
  answers "not found", but they can export the workflow and import it as
  their own copy, without its owner's connections or secret inputs. Whether
  a share should offer Duplicate is still open.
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

## Connections

A connection (an `IntegrationCredential` row) belongs to a person (`ownerType`
USER), a team (TEAM: `ownerId` and `teamId` are the team) or the organization
(ORG: `ownerId` is the org, in its home). A team's and the org's are read and
written one row at a time (`backend/data/shared_credentials.py`,
`shared_credential_access.py`), never by replacing a person's list.

- **Who may do what.** Team members use the team's connections; the team's
  admins add, give and remove them. The org's owner and admins may also
  remove a team's connection, in the team or not, but from outside the team
  they may not use it: no run reads it for them. Such a removal is
  audit-logged as `SHARED_CREDENTIAL_REMOVED` with `removedFromOutsideTheTeam`
  set. Every member uses the org's own; its owner and admins manage them
  (`OrgAction.MANAGE_ORG_CREDENTIALS`).
  Someone who may neither use nor remove a connection gets 404 for it, as if
  it didn't exist.
- **API.** Under `/api/integrations`: `GET /shared-credentials` (the org's,
  and the request's team's or `team_id`'s), `GET` and `DELETE
  /shared-credentials/{id}`, `POST /{provider}/shared-credentials` (an API
  key, a login or host-scoped headers; sign-ins come by giving), and `POST
  /credentials/{id}/give`. Responses never carry a secret.
- **Giving.** A member gives one of their own connections to a team or the
  org. The row keeps its id, so the workflows that name it keep naming it, and
  its `createdByUserId`. A sign-in (OAuth) acts as its person at the provider,
  so giving one asks for confirmation first. Giving refuses while triggers use
  the connection, and for AutoGPT-managed or ChatGPT (Codex) sign-ins, which
  stay with their account. It never happens in a personal organization.
- **Lifecycle.** Removing someone from the org and erasing their account
  delete only USER rows, so a team's and the org's connections stay. Deleting
  a team deletes its connections. Deleting the org only marks it deleted, so
  its connections stay stored but unusable: no request reaches a deleted org,
  and the refresh sweep skips it. Adding, giving and removing take the shared
  side of the tenancy locks that membership, role, team and org changes take,
  so none of them lands on a team or org being deleted. Removing still works
  after the org's collaboration access is switched off, so its admins can
  clean up.
- **Refresh.** `IntegrationCredentialsManager.shared(org)` runs the same
  refresh and locks over an owner's connections, keyed by the owner
  (`team:<id>`, `org:<id>`). The scheduler's idle sweep refreshes team and org
  sign-ins as it does people's. A lease or a refresh reads and writes the one
  connection, never the owner's whole list. The shared store refuses adding,
  removing and replacing connections, which go through
  `backend/data/shared_credential_access.py` with its role checks, and
  everything that belongs only to a person: the integrations record, with
  its sign-in state and managed credentials.
- **In runs.** A person's own run uses their own connections and, in the
  run's organization, the team's and the organization's that they may use
  (`backend/executor/run_credentials.py`). So a workflow that names a
  connection its owner gave away keeps running for them. The role is read
  again when the run validates and at each node: once they leave the team,
  the next node can't read it, and a connection they may not use reads as
  unknown, as a missing one does. Its title stays out of the run's record.
  Someone running a workflow shared with their team (a grant) does the same:
  a run never reads its workflow owner's own connections (SECRT-3068).

## Not yet

- Team-owned runs. A run of a team's workflow is still its starter's, on the
  connections the starter may use; running as the team comes next.
- Team-owned schedules, triggers and webhooks. Today a member's schedule on a
  team workflow is still theirs, so it stops when they leave.
- Cleaning up after a deleted team or organization. Deleting a team deletes
  its connections and deleting the organization keeps them, and neither
  revokes a sign-in's tokens at its provider, which stay valid until they
  expire or someone revokes them there.
- Publishing a team's workflow to the marketplace. Submission looks the
  workflow up by its person.
- Experts, chats, files and folders. A file is private to its person and kept
  where it was made: one uploaded on the Files page in the workspace that is
  open (the organization's home, or the selected team), a chat's in the
  chat's team. At the organization's home, the Files page lists the person's files
  in the home and in every team they're in (`include_team_files`).
