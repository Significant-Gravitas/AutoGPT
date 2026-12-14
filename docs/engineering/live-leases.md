# Live leases

How the backend keeps a write and a change of who may make it from crossing, and how it does that with the database manager running as several replicas.

## What a lease is

A membership or ownership change (removing someone from a team, a transfer, an unlink) takes exclusive advisory locks on what it changes, and waits for every holder of a shared lock on the same thing. A **live lease** is a shared hold on those locks, kept open across calls: a database manager process opens a transaction, takes the locks, checks the caller's access, and holds the transaction open until the caller releases the lease (`backend/data/tenancy.py`, `backend/data/live_leases.py`). While the lease is held, the change waits, so nothing the caller writes under the lease can land after the change.

There are six kinds:

| Kind | Locks | Taken by |
|---|---|---|
| Resource (`acquire_live_resource_lease`) | a member's org and team | writes on a member's behalf: Otto's turn setup, workspace writes |
| Resource scopes (`acquire_live_resource_scopes_lease`) | several orgs and teams at once | notifications that span teams |
| Graph attachment | workflows being attached or run | Otto scheduling a workflow, briefings, node runs on a granted credential |
| Alert condition delivery | alert conditions | briefings |
| Store listing version delivery | a listing version | review verdict notifications |
| Platform link | a chat platform link | bot chats |

The executor takes none of them: a run's outputs, its nodes' pre-flight charges and its completion posts are writes the database manager checks in their calls (see "A write the database manager checks in its call" below), and the run's close-out writes, its final status, stats and refunds, are made without a check.

A lease holds one of a few transaction slots in its process (three per kind for resource leases) and makes changes wait. So it is for short work bounded by database round trips. Long work, such as Otto's tool calls, replies and memory reads, and workflow steps, runs under **access checks** instead (`LiveResourceAccessGuard` in `backend/data/db_accessors.py`): the access is checked at the start and every second after, and the work stops at the first check that says no. What that work writes takes a short lease of its own.

## The switch: `LIVE_LEASES`

One setting says which leases are held (`backend/data/lease_mode.py`, `backend/data/lease_policy.py`):

| Value | Held | Without a pod address in Kubernetes |
|---|---|---|
| `off` (the default) | none | nothing is refused |
| `team_orgs` | leases on resources in a team org | team-org leases are refused; the rest go on |
| `all` | every lease | every lease is refused |

A lease that isn't held is still taken, renewed and released, and each succeeds; nothing waits on it. Taking it makes the check taking it always made: a resource lease, or a lease over several scopes, is refused to someone without access to it. The access checks long work runs under (`LiveResourceAccessGuard`) run whatever the setting. What `off` gives up is the wait: a removal, a transfer or an unlink no longer waits for a write already under way, so a write can land just after the change, as on `dev` today.

An unheld lease's id says so (`unheld:<uuid>`). It names no holder, so it is never routed. Whoever took it doesn't renew it and doesn't call to release it, and every database manager answers a renewal or release of one as granted, whatever its own setting.

Whoever takes a lease names it, so any caller can name its lease unheld, and no database manager holds a lease so named, even one set to `all`. The database manager's acquire calls must therefore stay internal, reachable only by the backend's own services, as all its calls are today. A caller from outside could otherwise take every lease unheld.

**Which org a lease is in.** Under `team_orgs`, a lease is held when any org it covers is a team org. Its caller names the orgs, so no lease reads its resource to find them:

- resource leases and multi-scope leases already name their org and team;
- graph attachment, alert condition and store listing version leases take `organization_ids` from their callers: the chat's org and the workflow's own (Otto scheduling), the notification's scopes (briefings, alerts, verdicts);
- the executor takes a graph attachment lease only for a run on an OWNER grant, which runs one member's workflow for another. The workflow's org then has two members, so it is a team org (a personal org has one), whatever org the run is in. That lease names no orgs, so `team_orgs` holds it;
- a platform link belongs to a person, and bot chats run in the owner's personal org, so `team_orgs` never holds its lease;
- under `team_orgs`, a caller that names no orgs gets its lease held.

Whether an org is a team org is read from `Organization.isPersonal` into the shared cache (Redis) for a minute (`lease_policy.is_team_org`), so a lease reads no database row to find out, only that cache. An org only ever turns from personal to team, by conversion, and a member could join it straight after, so the conversion makes every process read it as a team org before it commits (`converting_to_team_org`):

- it stores "team" over whatever the cache holds, just before the transaction that flips the org. If Redis doesn't take it, the conversion fails and nothing is converted;
- a process that read the org's row stores its answer only where none is stored yet (`SET NX`), so an answer read just before the flip can't replace "team";
- it stores "team" again after the commit. If that fails, it is only logged: the first entry lasts a minute, twice the 30 s bound on the conversion's transaction, so it outlasts the commit.

Nothing ever turns an org back, so a "team" entry is never withdrawn. A conversion that fails after the first write leaves its org reading as a team org for that minute, its leases held as under `all`.

**Both sides read it.** The database manager decides whether to hold a lease, by its own setting and the lease's orgs. Every service that takes leases reads it too: set to `off`, it asks no database manager which replica to name its leases after, and names each lease unheld, so no database manager holds it. A process holding its own leases (the API server) does both. Set the same value everywhere. While they disagree, as during a rollout, no work fails; only which leases are held changes:

| Taker | Database manager | What happens |
|---|---|---|
| `off` | any | Nothing is held: the taker names its leases unheld, and every database manager grants them so. |
| `team_orgs` or `all` | `off` | Nothing is held: the database manager grants each lease unheld, and the taker stops renewing it. |
| `team_orgs` or `all` | `team_orgs` | Team-org leases are held; the rest are granted unheld. |
| `team_orgs` or `all` | `all` | Every lease is held. Without a pod address, every one is refused. |

A taker doesn't tell `team_orgs` from `all`: it asks, and the database manager decides. So services can be switched in any order. The one thing that must come first is `DATABASEMANAGER_LEASE_HOST` on the database manager, before it is set to `team_orgs` or `all`.

**Turning leases on.** Nothing fails when a service misses the setting: it just takes no part in holding leases. So every service logs its value as it starts (`lease_mode.log_live_lease_mode`): `[ExecutionManager] Live leases: team_orgs (LIVE_LEASES)`, or `[ExecutionManager] Live leases: off; LIVE_LEASES is not set` where nothing set it. To turn leases on:

1. Set `DATABASEMANAGER_LEASE_HOST` on the database manager (the infra chart sets it from the pod's IP).
2. Set `LIVE_LEASES` on every service, not only on the database manager.
3. Check that each service's start-up line names the value you set, and that none says `LIVE_LEASES is not set`.

## Requests

An HTTP request to the REST or External API takes no lease. Its live-tenancy barrier (`backend/data/tenancy.py`, through `backend/api/live_auth.py`'s dependencies and in handlers) checks the caller's role under the same shared locks, in a transaction of the request's own. A request that writes holds them while it acts, so a membership change waits for the writes already under way, as it waits for leases; a request that only views lets go once checked (below). Which requests take the locks is decided in one place, `request_needs_locks` (`backend/data/lease_policy.py`). External API requests have no verified context to answer from yet, so their barriers always take their locks. On v1, the live check of a key or token (`permission_dependency` in `backend/api/external/middleware.py`) follows the same rule, `scope_needs_locks`, from what binding the credential to its scope found (`resolve_credential_scope`). A credential v1 binds to its owner's own personal org, in its default team, is read once with no row lock under `off` and `team_orgs`: a revocation doesn't wait for its requests under way, and is refused from its next one. A copy of it moved to another organization or team loses that mark (`APIAuthorizationInfo.bound_to`). Any other credential, and every one under `all`, takes `FOR SHARE` on its rows in the request's transaction, which a revocation waits for. v2 doesn't run this check: it verifies the key or token once, as it resolves the request's tenant (`resolve_request_auth`), so the rule changes nothing there.

| Caller | `off`, `team_orgs` | `all` |
|---|---|---|
| A personal org's owner, at its home or in its default team | no locks | locks |
| A personal org's owner, in another workspace of it | locks | locks |
| Anyone else in a personal org | locks | locks |
| A team-org member | locks | locks |
| A scope the request's context didn't verify, or a call outside a request | locks | locks |
| A database manager write checked in its call (below), by a personal org's owner at its home or in its default team | no locks | no locks |

**A write the database manager checks in its call.** A write listed in `SCOPED_WRITES` (`backend/data/db_manager.py`) whose call names the scope it writes for (`acting_for` in `backend/data/acting_for.py`, sent as the `X-Acting-For` header) runs inside that scope's barrier, in the one call (`checked_in_call` in `backend/data/scoped_writes.py`). It holds no lease, so `LIVE_LEASES` doesn't reach it. It reads the caller's membership first: in the caller's own personal scope that read is the answer and it takes no lock, and anywhere else it takes the locks and reads again under them. Its transaction lasts at most 30 s and waits at most 10 s for a lock, past which the call fails with a 503 its clients retry, three tries in all (`SCOPE_LOCKS_BUSY_ATTEMPTS` in `backend/util/service.py`). A node's pre-flight charge still waiting after the third fails the node and its run, with a message to start it again and no alert (`LOCKS_HELD_AT_BILLING` in `backend/executor/manager.py`). A write commits on its own connections, and a transaction the call opens holds only locks and the reads under them unless it is borrowed for data, by the code that opened it or by code it is handed to, which may write through it. A barrier inside the write that opens or borrows the check's transaction only for its locks, as a workflow's attachment barrier does, isn't counted (`Borrow` in `backend/data/tenancy.py`; each such borrow is reviewed and listed, with how many each function makes, in `backend/util/architecture_lock_borrows_test.py`, as is each function that passes its caller's borrow on). So, in a checked write, a transaction never borrowed for data can't fail the call once the work it guarded has returned (`live_request_transaction`). That holds for the check's own transaction, and for one a barrier inside the write opens, as the attachment barrier does where the check takes no lock, in the caller's own personal scope. A failure ending such a transaction, as when it outlived its 30 s, is recorded on the call (`transaction_overran` in `backend/data/checked_calls.py`), logged at error level, so Sentry files it, and counted (`overran`) rather than answered: a client would send the write again, a spend would be debited twice, and a workflow save would make another version. One that a task the write started records after the call has answered is logged at once, since nothing reads the call's record any more. Such a write's locks were let go before it committed, so a change can land first; that window is counted, not prevented. A transaction borrowed for data fails the call: what was written through it ended with it. Slow work outside the database that the write starts, such as a top-up charging a card, waits until the check has let go (`after_the_check` in `backend/data/checked_calls.py`). Only such a write does any of this (`backend/data/checked_calls.py`): every other call outside a request takes its locks and keeps its bounds as before.

**Why a personal org's owner takes none at its home and in its default team.** The changes that take the exclusive side are member additions, removals and role changes, team changes, ownership transfers, deletion and conversion. None can end an owner's access to their own personal org or its default team: a personal org refuses invitations, transfer and deletion, its owner can't be removed, and its default team can't be archived or left. So nothing would wait on the owner's requests there, and the transaction, the locks, the second membership read and the request slot bought nothing. That is also the scope an account may act in with organizations off, and the rollout check and `request_needs_locks` answer from the same predicate (`RequestContext.in_own_personal_scope`).

**Why another workspace of it takes the locks.** With organizations on, the owner can make more workspaces in their personal org, and those can be archived, or left. An archive deletes the workspace's memberships, keys and stored credentials. With the locks, an archive waits for the owner's requests under way there, and a request that arrives during one waits and is then refused; without them, a write under way could land in the workspace after the archive, such as a credential saved after the archive deleted the others.

**Reads let go after the check; writes hold.** Where the locks are taken, a route whose live dependency asks only for view actions (`only_views` in `backend/data/tenancy.py`; today `VIEW_RESOURCES` with `VIEW_AGENTS` or `VIEW_EXECUTIONS`, on 31 GET routes: the library, workflows, runs, schedules and search among them) takes them, reads the membership, and commits before its handler runs (`requires_live_resource_permission`'s default). Every other route holds them until its handler returns, and so does a GET that writes, saying `hold_until_return=True`: `GET /api/builder/search` records the search, and `GET /api/home` seeds each expert's credential allow-list the first time its roster reads it. Two routes still let go and check again after acting, as before: block execute and file upload.

- **What a read keeps.** It is checked under the locks, so a removal under way is waited for and its result read, and a request that arrives after a removal is refused. A removed member's next request is refused.
- **What it gives up.** A read under way when a removal commits finishes, and can include rows written in that moment. It writes nothing, so nothing lands late. Holding the locks bought only that, at the cost of a request slot held across the whole handler, its calls to the scheduler included: 2 such reads per process at once.
- **Its handler's barriers answer from the check.** Before it checks, the live dependency of a route that only views opens a record of what each of the request's own barriers reads under a scope's locks (`answer_views_from_checks` in `backend/data/request_scopes.py`). Once the locks are let go, a barrier that only views the same scope answers from that record: no second transaction, lock statement or membership read. A barrier that creates, runs or deletes takes the locks again and holds them while it acts. A lease never answers from it: with the request's locks let go, the lease takes its own on the lease pool, and no change can be waiting on the request for them. The latest read of the caller's org membership stands: one that finds them no longer in the scope forgets every check of that org, and one with other org roles forgets the checks made with the old ones. The record ends with the request, as the verified record does, and shuts then, so a task that outlives the request neither records into it nor answers from it. Every other request never opens it: one that writes, the two above that let go after acting included, and one on the External API. Each of its barriers takes its scope's locks and holds them while it is open, a view barrier's included.
- **A view barrier guards no write.** A write takes a barrier that creates, runs or deletes on the scope it writes into, held until it has written, wherever it is called from. Forking a library entry views the source and writes the copy, so it checks the scope the copy goes to for creating and holds it while it copies (`fork_library_agent`), on the web route, whose own check already holds it, and on the External API's, whose check doesn't. A route whose actions only view but that writes says `hold_until_return=True`. `backend/util/architecture_live_views_test.py` lists every route that lets go after its check, every route that only views and holds anyway, and every call of a barrier that may only view, with what it guards, so a new one fails until someone has looked at it. It also fails if a barrier it doesn't scan starts answering from a check: today only the barriers that say whether they only view can, and the organization barrier the spend views read roles under (`live_org_context_barrier`) takes and holds its locks wherever it runs. One write still runs under a view barrier, on purpose: leaving a chat, or taking someone out of it, needs only view, so `remove_participant` deletes under `_live_chat_people_action`'s view barrier. Its route has no check that lets go, so that barrier holds its locks while it deletes.
- **Someone who only views a team** (`RequestContext.team_view_only`) reads through the same routes. Whether a request lets go is decided by the route's actions, never by the caller's role, so their reads let go after the check too, and what was read for them answers only barriers that view.

**The owner is still checked on every request.** The request context reads the membership with its org and team (`get_request_context`) and refuses one that isn't active, a deleted org, a team that isn't the caller's and a scope the rollout doesn't allow. The barriers answer from what that read verified: a record kept for that request only (`backend/data/request_scopes.py`, made fresh for each request by `RequestScopesMiddleware`). Nothing verified is kept between requests.

**A workflow's own lock: the owner's views go without it, writes take it.** A view of a workflow takes the workflow's attachment lock, the shared side of `agent-graph:{id}`, only where its scope takes the live-tenancy locks. Every view decides in one place, `view_takes_workflow_locks` in `backend/data/tenancy.py`, which asks the same rule: the library view (`get_library_agent`), the graph view (`GET /api/graphs/{id}` and `/api/graphs/{id}/versions/{version}`), the version list (`GET /api/graphs/{id}/versions`), and the owner's view of a listing version the Marketplace doesn't list (`live_agent_graph_access_barrier`). That last one's route verifies no organization, so nothing answers for it and it always takes the lock. The others, by a personal org's owner, at its home or in its default team and outside `all`, take no lock at all. What they give up: a view that overlaps one of the changes that take the exclusive side, deleting one of the workflow's runs or connections, a workflow grant or a transfer, returns the workflow as it was just before that change or just after it, instead of waiting for it. A view writes nothing, so nothing lands late. Every other view takes the lock: every team-org view, and a personal owner's in another workspace of the org or under `all`. Every write takes it, everywhere: saving a workflow the shared side, the changes above the exclusive side.

Which scope decides: the one the view's access check reads. The library view checks the entry's own organization and team. The graph views check the request's scope, so the lock-free decision follows the request's scope, and it also covers a marketplace copy in the owner's library and a workflow reached through a grant. One exception: a graph that lives in another workspace of the request's organization takes the lock, as a view checked in that workspace does (`workflows_in`), whichever way it was reached. An export (`for_export`) leaves out where the graph lives, so it always takes the lock. The access checks are the same either way.

Where a route locks a workflow and the request has no transaction open, its lock is taken in a transaction that stands in for the request's own (`_request_or_direct_transaction`): on a request slot, and shared by the barriers nested in it, so the request holds one transaction at most however many workflows it locks. That is the case for a personal owner's writes, and for a team-org view, whose check has let go by then: it takes a slot twice, in sequence, never nested, the check's and then the workflow lock's. Scope barriers nested in it share it too. The slot matters: the transaction is held while the guarded reads run on other pooled connections, and without the limit, 16 such reads at once on a 12-connection pool held every connection and stalled the process until the pool timed out. So nothing slow runs under a view's workflow lock: the library view reads its schedules from the scheduler beside the lock, not under it.

**What it gives up.** If the owner's personal org is converted to a team org while one of their requests is running, that request finishes without the locks, a streaming response to its end. Their next request takes them.

**Unlike leases, team orgs take the locks under `off` too.** The request path stays safe whatever the setting, so the first team orgs don't depend on `LIVE_LEASES` being `team_orgs` before they exist.

**Request slots.** A request's locks are held in a transaction on the shared Prisma pool, so a process allows at most 2 such transactions at once (`backend/data/request_slots.py`). Only the check that admits a request, in the live auth dependencies and the External API's first check of a key or token, waits at most 10 s for one, then answers 503 with `Retry-After`. Every other wait has no bound: a check after a route has acted, a webhook's trigger and work outside a request would be refused after doing something no one would retry. A team-org view's workflow lock, taken after its check let go, waits without a bound too. `autogpt_live_request_slots_in_use` and `autogpt_live_request_slot_wait_seconds` (by `outcome`) show when the limit binds.

**One request, one slot.** While a request's transaction is open, the tasks its handler starts (`asyncio.gather`, `create_task`) share it rather than ask for slots of their own, and take turns running their barriers' statements on it (`live_request_transaction`). A child that asked for a slot would wait for its request's, which waits for the child; two such requests at once would hold both slots and wait on each other for good. Sharing one database session has two consequences. The locks a child takes are the request's: they last until the request's transaction ends, not until the child's barrier does. And they don't exclude the request's other tasks, as advisory locks don't within one session, so two children's exclusive locks on the same workflow don't keep them apart. A task the request started that is still inside a barrier on the transaction when the request ends it, one that joined the transaction or reuses locks taken in it, would go on without those locks: plain `asyncio.gather` leaves siblings running when one raises. So the request cancels such tasks and waits for them before it ends the transaction, and then waits for a turn still under way, even if it is cancelled again meanwhile. Both waits together last at most 5 s (`LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS`): a task that ignores its cancel stays running, and the request ends its transaction without it rather than hold its slot for good. `autogpt_live_request_transactions_outlived_total` counts each such task once, by `outcome`: `cancelled`, `unfinished`, or `refused` for a task that uses the transaction after it ended. Work that can outlive the request, such as a background task, starts without its transaction, held scopes and record (`context_without_live_tenancy_scopes`), and takes locks of its own. A lease's holder task is the exception. It reads a scope the request holds from the request: asked for again from the lease pool's own session, the shared locks would queue behind a membership change already waiting for the request, and the lease would never be granted. Its transaction is on the lease pool, never on a request slot. A task that still asks for a slot while its request holds one, on a transaction it can't share, is counted in `autogpt_live_request_slot_nested_waits_total`; the backend's tests and CI's journeys refuse it instead (`FAIL_NESTED_REQUEST_SLOT_WAITS`). Only `backend/data/tenancy.py` takes slots, and only it and the External API's credential check open a request's transaction (`backend/util/architecture_request_slots_test.py`).

## Names, renewal and release

A caller names its lease (`lease_id`) and gives it an idle window (`backend/data/live_leases.py`):

- an acquire retried under the same name gets the same lease;
- a release of a name still being acquired ends that acquisition;
- a release that arrives first refuses a later acquire of the name, for 60 s;
- a lease that isn't renewed within its idle window ends on its own. A holder that can renew (`LiveResourceLeaseGuard`'s heartbeat, every 0.5 s) uses 10 s; synchronous holders, which can't, use 60 s.

`acquire_named_lease` in `backend/data/db_accessors.py` names a lease, and releases the name in a task of its own if the acquire fails or is cancelled, so a lease granted anyway doesn't stay held.

## Routing to the replica that holds a lease

The database manager runs as a Kubernetes deployment of several replicas (4-25 in dev and prod) behind one service, which sends each call to any replica. A lease lives in the memory of the replica that granted it, so every later call about it has to reach that replica (`backend/data/lease_holder.py`):

- Each database manager makes an instance id when it starts, and advertises its pod's address from `DATABASEMANAGER_LEASE_HOST` plus its port (`live_lease_holder`).
- A client asks a database manager which one it is and names its leases after that holder for 30 s: `<uuid>@<instance>@<address>`. Pins expire, so leases spread across replicas.
- The RPC client sends every call about such an id straight to its address (`AppServiceClient.route`, used by the database manager's clients), with a 2 s connect timeout and three quick tries, never the long retry other calls get.
- A database manager answers a call about an id that names another instance with `WrongLeaseHolder`, a 409. A replica restarted at the same address has a new instance id, so it refuses the ids of the one before.
- A client whose holder can't be reached, or turns out to be another, drops the pin and tries the acquire once more on a fresh holder.

An id that names no holder comes from a caller in the same process as its leases (the API server holds its own) or from a stack whose database manager advertises no address, as in docker compose, which runs one replica.

**`DATABASEMANAGER_LEASE_HOST` is required wherever the database manager runs as more than one replica and holds leases.** A database manager in Kubernetes without it logs an error at start and refuses every lease it would hold with `LeaseRoutingUnavailable`, rather than grant leases that later calls would reach only by chance: every lease under `all`, team-org leases under `team_orgs`. Under `off` it holds none, so it refuses none and logs only a note. The infra chart sets it from the pod's `status.podIP`.

## Failure modes

| Event | What happens |
|---|---|
| A replica crashes | Its transactions end and the locks drop. Renewals can't connect, and the work under each lease stops after its 5 s grace. |
| A replica is stopped in a rollout | The same, for the leases it held: their work fails and its caller retries. Draining a replica before it stops is still to come. |
| A call reaches the wrong replica | `WrongLeaseHolder`; the work fails closed, and the client re-pins on its next acquire. |
| No address in Kubernetes | Every lease the database manager would hold is refused with `LeaseRoutingUnavailable` (none under `off`), and it logs why at start. |
| Services disagree about `LIVE_LEASES` | Fewer leases are held for a while; nothing fails (see the table under "The switch"). Each service's start-up log says its value. |

Under `off`, a database manager's log shows acquires, each one an access check, and no renewals or releases: an acquire count with no matching releases is not a leak there.
