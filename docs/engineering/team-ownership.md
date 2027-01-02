# Team ownership

A team, or an organization itself, can own things. A person's departure,
or the erasure of their account, never takes away what their team owns.

It covers workflows and their library entries, connections and experts.
Schedules, triggers and runs follow, then chats and files (see "Not yet"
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
`AgentGraph_owner_matches_placement`, `LibraryAgent_owner_matches_placement`
and `Expert_owner_matches_placement`. An expert's person is its `ownerUserId`,
and no organization owns one yet.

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
They do read who is in any team, a private one too, since they add and remove its
members; everybody else reads that of an open team or one they are in
(`GET /api/orgs/{org_id}/workspaces/{ws_id}/members`).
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
any other here: the role adds billing and the list of who is invited, and takes
nothing away. Archived teams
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
  The API reports each entry's `owner_type`. The list, its search and the
  counts show what the reader can open: their own entries and those their team or
  organization keeps, never a colleague's own (`usable_entries_where` beside
  `may_use_entry`). Work still owned by its maker is so listed only to them, until
  they give it to the team.
- **Shared with another team.** A share opens the workflow to that team as a
  shared copy, in the version it was shared at or, if it follows the latest,
  the active one. "Can view" only opens it. "Can run" also runs it, in the
  team it was shared with, as the person running it and on connections they
  may use. The API lets them schedule it too; the builder offers only Run.
  Neither lets them change it. The builder offers no Duplicate, whose route
  answers "not found", but they can export the workflow and import it as
  their own copy, without its owner's connections or secret inputs. Whether
  a share should offer Duplicate is still open. The list of what one's teams
  received (`orgs/received_grants.py`) says who shared each, whether it starts by
  itself, and the team that owns it, unless that is a private team the reader may
  not see.
  Sharing, changing a share and stopping one are audit-logged as
  `GRAPH_SHARED_WITH_TEAM`, `GRAPH_SHARE_CHANGED` and `GRAPH_SHARE_REMOVED`, with the
  version (`orgs/share_log.py`), also when the workflow moves to another organization,
  which ends its shares. One that goes with an account, a membership or an organization
  leaves no row. Nothing shows these rows; a share's `first_version` is read from them.
  They name the team, so they are only for those who may see the shares.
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
  admins, and the org's owner and admins who are in the team, add, give and
  remove them. The org's owner and admins may also remove a team's connection
  from outside the team, but not use it: no run reads it for them. Such a removal is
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

## Experts

A team can own an expert (`backend/api/features/experts/team_experts.py`). It
has `ownerType` TEAM, `visibility` TEAM and no `ownerUserId`.
`createdByUserId` is who hired it: kept when they leave, null once their
account is erased.

An expert's team says nothing about its owner: a person's hire in a company
sits in the General team and is still theirs alone. `ownerType` decides.

- **Who may do what.** Everyone who may see the team reads its experts, prompts
  included. The spending limits, who hired it and whether one of its routines needs
  someone responsible are left out for someone who only looks at the team, except
  the org's owner and admins. One team
  setting, `Team.expertManagers`, says who manages them, meaning hires, changes,
  pauses, resumes and archives them, runs their routines and gives them
  connections and workflows: the team's admins (the default) or every member.
  The org's owner and admins who are in the team always do, whatever their role
  there and the setting. The team's settings are changed by its admins and by the
  org's owner and admins. Without being in the team, the org's owner and admins
  may pause and archive its experts and switch their routines off, and nothing
  else there; the audit row then has `fromOutsideTheTeam`. Changing the setting
  is audit-logged as `TEAM_EXPERT_MANAGERS_CHANGED`.
- **Plan.** The organization's plan decides, not the person's. Hiring, raising,
  adding a workflow and resuming need one. Reading, changing, pausing, archiving
  and removing don't.
- **Pictures.** Built-in ones only. An upload is private to whoever made it, so
  opening it to the team needs a check that it belongs to whoever set it.
- **The rule.** `expert_access` in `backend/data/expert_access.py` answers for a
  row, and `team_expert_standing` for a person in a team. Every write goes
  through `changing_team_experts`, which takes the shared side of the tenancy
  locks, reads the role and writes in one transaction.
- **Separate from a person's.** `get_expert`, `list_experts` and everything built
  on them ask for the person's own expert and don't find a team's. A team's
  have their own routes, under
  `/api/orgs/{org_id}/workspaces/{ws_id}/experts`. A feature is opened to
  team experts by giving it a check of its own, not by widening
  `owner_access_where`.
- **Hiring.** A team hires each roster template once, by a partial unique index
  (`Expert_teamId_sourceTemplateId_team_owned_key`), and hires take a lock per
  team. The caps are counted per team, and are a team's own numbers: 50 active,
  500 raised.
- **Its Soul.** Several people may change it, so its name and texts have a version
  (`soul_version`). A save that sends the version it was written on is refused with
  409 (`soul_changed`) once somebody saved others.
- **Workflows.** Those of a team's expert are library entries the team owns, in
  the library of every member. Members open and run them; an entry a team owns
  lets its members read the workflow it names, and nobody else. Only who manages
  the team's experts may hide, archive or favorite an entry one of them has, or
  change its version or settings. Whoever may edit the team's own workflow still
  saves and activates its versions, and its experts run the active one.
- **One workflow, once.** An expert, a team's or a person's, has a workflow in one
  version. Installing it again in any version, from the library or the
  Marketplace, adds nothing, and the answer says so (`already_there`,
  `experts/workflow_once.py`). The way to a newer version is the library entry's
  update, which moves every expert that has the entry. The entry a team keeps for a
  Marketplace workflow takes only a version the Marketplace has. Schedules and
  triggers keep the version they were made with.
- **Connections.** It uses the ones it was given (`ExpertCredential`), one at a
  time, by whoever manages the team's experts, who may give it a connection its
  team or its organization owns (`team_expert_grants.py`). Giving needs a plan.
  Each time one is given or taken away leaves an audit row. A connection is read
  with its owner every time (`backend/data/team_expert_connections.py`), so one
  that was removed or moved is gone at the next call, in the middle of a turn
  too. It's looked at again after every wait for a lock or a refresh, and nothing
  of it is cached: a swap or a shell command that asks about several reads them
  once (`one_look`). With organizations switched off for them, whoever manages the
  experts can still take a connection back. Someone who only looks at the team
  sees which services, not which accounts, and not the address of an MCP server
  the team added itself.
  Archiving the expert takes its connections away, and hiring it again doesn't
  bring them back.
- **Never a person's own.** Where work starts (a chat turn, a tool, a run, a step
  of it, the proxy that puts keys into a sandbox's requests), `acting_as` says a
  team's expert is at work, once it's checked that the person is in its team.
  While it does, `turn_connections`
  (`backend/integrations/expert_connections.py`) reads only what the expert was
  given, and the person's own store refuses to open
  (`PersonalConnectionsClosedError`). The expert's connections answer only for the
  person who started the work. A team's expert with nobody who may start its work
  is refused, and a tool call says so. One whose row is gone was a person's own (a
  team's is only ever archived), and its work goes on as before. `architecture_team_expert_connections_test.py`
  lists every module that opens a store and what a team's expert gets there.
- **What that leaves out.** Its chats run on the platform's model, never on a
  member's ChatGPT or Copilot sign-in. Its shell holds no key: in a box
  behind the swap proxy it gets placeholders, and in any other no connection at
  all, which it says. The proxy can be on for some people's boxes only, so this
  goes by the box, not by the setting. It can't post through a posting profile,
  which belongs to one person, and its computer doesn't mount the person's files.
- **Chats.** Where approvals are enforced for them, a member of the team
  chats with it. The chat is theirs, private to them, and sits in the expert's
  organization and team (`team_expert_chats.py`). Whether they may still work
  with it is asked for every turn, so leaving the team or archiving the expert
  ends the chat at the next message. Someone who only looks at the team is told
  to join it. What such a chat holds stays readable for its person while they are
  in the team, also once the expert is archived or approvals are switched off, as with
  their own expert's.
  - `ChatSessionMetadata.team_expert` marks the chat. The server sets it, and it
    decides what the chat is given; it is never the permission.
  - It calls only the tools in `TEAM_EXPERT_ALLOWED_TOOLS`
    (`copilot/session_permissions.py`). `tools/base.py` refuses any other,
    however it is called.
  - Its computer is the chat's own, with no volume, so nothing one member did is
    there for another. It's stamped with the expert, so a chat with anybody else
    never goes on with it, one that reuses the chat's id included. The same
    person's new chat with the same expert and that id still can, until the
    clean-up of the deleted chat has forgotten or ended it.
  - The page shows it, and a link to its screen, good for a day, opens, only while
    the person may go on with the chat. Closing one that is open already when they leave comes with SECRT-4360.
  - The swap proxy and the box's set-up learn the expert from the chat
    (`chat_actor`). A key the expert no longer has isn't put into a request, once the
    proxy has let go of the answer it holds (up to 15 seconds), and is still removed
    from what the computer gets back.
  - It neither reads nor feeds anybody's memory, and learns no skill. Nor is it
    told what the person told Otto about themselves, or which experts and chat
    platforms are theirs. It is told what its organization says about itself, as
    every chat there is (`organizations-rollout.md`).
  - A block is handed the person's id, so it could use what is kept under that
    with no connection. A team's expert runs only a block that says it does
    nothing with it: by its `person_use`, or in `blocks/_person_unaware.py` for
    those there were before a block had to say. **A new block that says nothing is
    refused for a team's expert**, by name, and for nobody else. `Block.execute`
    refuses it, in a chat and in a workflow. `architecture_block_person_test.py`
    reads the blocks' source and checks one thing: whether a block can tell whose
    run it is. It can't see whether one that can uses what is the person's:
    `NOTHING_OF_THEIRS` is for the author and the reviewer to check. What
    "Persist information" saves is kept apart for each expert and person.
  - The approval mode its managers give it is the loosest a chat with it may
    have. A member may choose a stricter one. Asking for a looser one answers
    409. An open chat that is looser moves to it at its next turn, and a page
    that still names the old mode with its messages isn't refused. A member's
    standing answers ("always allow") only count where they ask more: those for
    all their Experts don't reach these chats, and the cards here offer none.
    If approvals are switched off, or can't be read, while a turn runs, every
    call an approval could have been asked for is refused (`copilot/gate`). Only
    one whose card the person has already approved still runs, once.
  - The person's own Otto neither finds the chat nor writes into it. The files the
    chat saves are the person's, in the team, so their Otto there can read and
    change them. The expert takes no temporary upload, only files of its chat.
  - `POST /api/chat/sessions` refuses it (409) unless `llm_auth_provider` is
    `platform`, so the page has to send that, whatever sign-in the person uses
    by default.
  - Not allowed: a Local PC, other people in the chat, a link to it, and handing
    work over, either way.
  - **After leaving the team** the person can neither read nor delete the chat,
    since it may hold what the team's accounts answered. It stays, and so does
    its computer, paused, which nobody can open anew. Erasing the person's account
    removes both (`data/account_erasure`: the rows, the files, the computers).
    Deleting the chat while still in the team removes both too. Archiving the
    expert or deleting the team removes neither.
  - **Who has it.** No flag of its own: whoever has organizations on and
    approvals enforced (`copilot-auto-mode` on, or its variant `enforce`; `shadow`
    counts as off). Without approvals the expert would ask nothing, so these chats
    are refused. `team_expert_chats_enabled` (`api/features/orgs/rollout.py`) is
    the only place that decides it, so a flag of its own can go back in there.
    **Enforcing approvals for people who use organizations therefore opens these
    chats to them.** An older worker has none of these checks, so first the
    database manager, the copilot and graph executors and the credential swap
    service all run this release. With either
    switched off, no new chat, no new message and no waiting turn starts; a turn
    that is running may finish, without what an approval could have been asked for,
    but its shell loses the team's connections, within a minute or two.
- **Runs.** In a chat with it, a member has it run the workflows its team gave
  it, now and never on a schedule, from a trigger or as a preset.
  - The run is the member's: private to them, in the expert's organization and
    team, with the expert's name on it. The company pays.
  - The expert is at work in every step, the workflows inside it included
    (`executor/utils.py`). One that would lose its name is refused, because it
    would be the member's own run, with all that is theirs. A run that is
    resumed asks again whether the member may work with the expert.
  - It opens the files of the chat it was started from and no others
    (`ExecutionContext.files_session_id`), and its result is posted there.
  - Its limits count the work of all members together. The weekly one pauses it
    for everybody. Past the approval threshold its work is refused rather than
    held, also for a workflow inside one that runs already, because the member may
    not be the one to approve; whoever manages the
    team's experts approves for all (`team_expert_spending.py`), resets a limit
    or resumes it, each with an audit row.
  - It runs with the settings of the entry the expert has, never another of the
    team's, and the workflows inside it with the same. When that entry gives way to
    another of the team's that moves onto its version, the one that stays takes over
    those settings (`settings_experts_run_with`). A member's answer to a step
    that waits is refused while the expert is paused, or these chats are switched
    off for the member, so it can be given again later. If that happens just as the
    answer is saved, the run waits, and the regular check for answered runs
    (`resume_answered_runs`) picks it up once it may go on, within seven days of the
    answer. After that it stays paused: the member starts the workflow again, and
    only the v2 API can stop the old run, as the library page offers no Stop for a
    run that waits for an answer (SECRT-4399).
  - Archiving the expert, or the member leaving the team, doesn't end a waiting run
    at once: it ends, with the reason, when the member answers, or when the regular
    check finds it, within seven days of its last answer.
  - Its limits are checked when a run starts and aren't held for it, as for a
    person's own expert, so runs that go at the same time can pass one by what they
    cost. A run that has started may finish after its answer, also past the daily and
    5-hour limits and the approval threshold; what it starts inside is refused.
    Holding the limits for runs that start together is SECRT-4406.
- **What it can't do yet.** Remember, learn a skill or run a routine. Those work
  on a person's memory, skills and schedules.
- **Leaving and erasure.** Nothing happens to it when its hirer leaves. Erasing
  someone who is the only member of an org deletes the experts its teams own.
- **Deleting a team** archives its experts in the same write, each with an audit
  row, and takes their connections. They stay with the team, out of reach, as its workflows.

## Not yet

- Giving your own expert to a team. Its memory and skills are stored under its
  person and would go with their account.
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
- Chats, files and folders. A file is private to its person and kept
  where it was made: one uploaded on the Files page in the workspace that is
  open (the organization's home, or the selected team), a chat's in the
  chat's team. At the organization's home, the Files page lists the person's files
  in the home and in every team they're in (`include_team_files`).
