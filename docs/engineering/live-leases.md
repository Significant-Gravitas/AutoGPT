# Live leases

How the backend keeps a write and a change of who may make it from crossing, and how it does that with the database manager running as several replicas.

## What a lease is

A membership or ownership change (removing someone from a team, a transfer, an unlink) takes exclusive advisory locks on what it changes, and waits for every holder of a shared lock on the same thing. A **live lease** is a shared hold on those locks, kept open across calls: a database manager process opens a transaction, takes the locks, checks the caller's access, and holds the transaction open until the caller releases the lease (`backend/data/tenancy.py`, `backend/data/live_leases.py`). While the lease is held, the change waits, so nothing the caller writes under the lease can land after the change.

There are six kinds:

| Kind | Locks | Taken by |
|---|---|---|
| Resource (`acquire_live_resource_lease`) | a member's org and team | writes on a member's behalf: workflow steps' outputs, Otto's turn setup, workspace writes |
| Resource scopes (`acquire_live_resource_scopes_lease`) | several orgs and teams at once | notifications that span teams |
| Graph attachment | workflows being attached or run | Otto scheduling a workflow, briefings, node runs on a granted credential |
| Alert condition delivery | alert conditions | briefings |
| Store listing version delivery | a listing version | review verdict notifications |
| Platform link | a chat platform link | bot chats |

A lease holds one of a few transaction slots in its process (three per kind for resource leases) and makes changes wait. So it is for short work bounded by database round trips. Long work, such as Otto's tool calls, replies and memory reads, and workflow steps, runs under **access checks** instead (`LiveResourceAccessGuard` in `backend/data/db_accessors.py`): the access is checked at the start and every second after, and the work stops at the first check that says no. What that work writes takes a short lease of its own.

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

**`DATABASEMANAGER_LEASE_HOST` is required wherever the database manager runs as more than one replica.** A database manager in Kubernetes without it logs an error at start and refuses every lease with `LeaseRoutingUnavailable`, rather than grant leases that later calls would reach only by chance. The infra chart sets it from the pod's `status.podIP`.

## Failure modes

| Event | What happens |
|---|---|
| A replica crashes | Its transactions end and the locks drop. Renewals can't connect, and the work under each lease stops after its 5 s grace. |
| A replica is stopped in a rollout | The same, for the leases it held: their work fails and its caller retries. Draining a replica before it stops is still to come. |
| A call reaches the wrong replica | `WrongLeaseHolder`; the work fails closed, and the client re-pins on its next acquire. |
| No address in Kubernetes | Every lease is refused with `LeaseRoutingUnavailable`, and the database manager logs why at start. |
