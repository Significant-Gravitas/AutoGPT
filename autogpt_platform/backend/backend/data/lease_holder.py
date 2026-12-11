"""Which database manager holds a lease.

A lease lives in the memory of the database manager that granted it
(`backend.data.live_leases`), and the database manager runs as several
replicas behind one service, which sends each call to any of them. So a
lease's id names the process holding it, as ``<name>@<instance>@<address>``:
the instance id the process made when it started, and the address its pod is
reached at. A client names its leases after a holder it asked a database
manager for (`live_lease_holder`); the RPC client sends every call about such
an id straight to that address (`DatabaseManagerAsyncClient.route`); and a
database manager refuses an id that names another instance
(`WrongLeaseHolder`), as one restarted at the same address does.

An id that names no holder was made in-process (the API server holds its own
leases), or where the database manager advertises no address: a stack running
a single replica of it, such as docker compose. So is the id of a lease that
isn't held (`backend.data.lease_mode`), which any replica answers.
"""

import logging
import os
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from backend.data.lease_mode import live_lease_mode
from backend.util.exceptions import ConflictError
from backend.util.settings import Config, LiveLeaseMode

logger = logging.getLogger(__name__)

LEASE_HOST_ENV = "DATABASEMANAGER_LEASE_HOST"
"""The address other pods reach this database manager at, its pod's IP. Set by
the deployment; unset wherever a single replica runs."""

INSTANCE_ID = uuid4().hex

PIN_SECONDS = 30.0
"""How long a client keeps naming its leases after the same database manager,
so its leases spread across replicas as pins expire."""

_refusing_leases = False
_pins: "dict[int, tuple[LeaseHolder | None, float]]" = {}
"""Each lease client's pinned holder and when it expires, by the client's
id. A process can hold some leases itself and take others from the
database manager, from threads without a connection; they mustn't share."""


class LeaseHolder(BaseModel):
    instance: str
    address: str


class WrongLeaseHolder(ConflictError):
    """The lease's id names another database manager: the call reached the
    wrong replica. A conflict, not the loss of the lease, and not retried."""


class LeaseRoutingUnavailable(ConflictError):
    """This database manager runs as one of several replicas but advertises
    no address, so a lease it granted could not be reached again: set
    `LEASE_HOST_ENV` on its deployment."""


async def live_lease_holder() -> LeaseHolder | None:
    """This database manager, for a client to name its leases after; None
    where it advertises no address."""
    return own_holder()


async def pinned_holder(lease_db) -> LeaseHolder | None:
    """The database manager this process names its leases after: whichever
    replica answered *lease_db*'s `live_lease_holder`, for `PIN_SECONDS`, or
    until `drop_pin`."""
    pin = _pins.get(id(lease_db))
    if pin is not None and monotonic() < pin[1]:
        return pin[0]
    holder = await lease_db.live_lease_holder()
    _pins[id(lease_db)] = (holder, monotonic() + PIN_SECONDS)
    return holder


def pinned_holder_sync(lease_db) -> LeaseHolder | None:
    """`pinned_holder` for synchronous code, with a synchronous *lease_db*."""
    pin = _pins.get(id(lease_db))
    if pin is not None and monotonic() < pin[1]:
        return pin[0]
    holder = lease_db.live_lease_holder()
    _pins[id(lease_db)] = (holder, monotonic() + PIN_SECONDS)
    return holder


def drop_pin(holder: LeaseHolder | None) -> None:
    """Stop naming leases after *holder*, one that couldn't be reached or
    turned out to be another: the next lease asks for a holder again."""
    for client, (pinned, _) in list(_pins.items()):
        if pinned == holder:
            del _pins[client]


def own_holder() -> LeaseHolder | None:
    host = os.environ.get(LEASE_HOST_ENV)
    if not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    return LeaseHolder(
        instance=INSTANCE_ID, address=f"{host}:{Config().database_api_port}"
    )


def lease_holder_address(params: dict[str, Any]) -> str | None:
    """Where an RPC call with *params* must go: the address of the database
    manager its ``lease_id`` names, or None for any replica. An address that
    isn't a plain host and port routes nowhere; the replica that gets the
    call then refuses it, as the id names another instance."""
    lease_id = params.get("lease_id")
    holder = holder_of(lease_id) if lease_id else None
    if holder is None or not _ROUTABLE_ADDRESS.fullmatch(holder.address):
        return None
    return holder.address


_ROUTABLE_ADDRESS = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[0-9A-Za-z.-]+):[0-9]{1,5}")


def named_lease(holder: LeaseHolder | None) -> str:
    """A new lease name, naming *holder* when there is one."""
    name = str(uuid4())
    if holder is None:
        return name
    return f"{name}@{holder.instance}@{holder.address}"


def holder_of(lease_id: str) -> LeaseHolder | None:
    """The holder *lease_id* names, or None for an id that names none."""
    _, routed, holder = lease_id.partition("@")
    if not routed:
        return None
    instance, _, address = holder.partition("@")
    return LeaseHolder(instance=instance, address=address)


def require_held_here(lease_id: str) -> None:
    """Raise unless *lease_id* names this process or no holder at all."""
    holder = holder_of(lease_id)
    if holder is not None and holder.instance != INSTANCE_ID:
        raise WrongLeaseHolder(lease_id)


def require_routable() -> None:
    """Raise when this database manager can't grant a lease a client could
    reach again (`refuse_unroutable_leases`). Asked only of a lease it is
    about to hold: one granted unheld needs no route back."""
    if _refusing_leases:
        raise LeaseRoutingUnavailable(
            f"database manager has no {LEASE_HOST_ENV}; refusing leases"
        )


def refuse_unroutable_leases() -> None:
    """Called as the database manager starts. In Kubernetes it runs as
    several replicas behind one service, and without an address to route by
    every later call about a lease it granted would land on a replica at
    random: so it refuses every lease it would hold, loudly, rather than grant
    ones that fail later at random. With leases off it holds none, so it
    refuses none (`backend.data.lease_mode`)."""
    global _refusing_leases
    _refusing_leases = bool(os.environ.get("KUBERNETES_SERVICE_HOST")) and (
        own_holder() is None
    )
    if not _refusing_leases:
        return
    mode = live_lease_mode()
    if mode is LiveLeaseMode.OFF:
        logger.info(
            f"{LEASE_HOST_ENV} is not set on this database manager, which runs "
            "in Kubernetes. Live leases are off, so none is held or refused; "
            "set it before turning them on"
        )
        return
    refused = (
        "every lease on a resource in a team org"
        if mode is LiveLeaseMode.TEAM_ORGS
        else "every lease"
    )
    logger.error(
        f"{LEASE_HOST_ENV} is not set on this database manager, which runs "
        f"in Kubernetes: {refused} is refused until the deployment sets it "
        "to the pod's IP"
    )
