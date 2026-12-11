"""The live-lease switch, and the leases it lets go unheld.

`Config.live_leases` (``LIVE_LEASES``) says which leases are held
(docs/engineering/live-leases.md):
- ``off`` holds none. Taking, renewing and releasing a lease succeed, so
  nothing waits on one, and no database manager needs an address to route by
  (`backend.data.lease_holder`). Taking one still makes the check it makes on
  the way in: a resource lease is refused to someone without access.
- ``team_orgs`` holds only leases on resources in a team org
  (`backend.data.lease_policy`); a personal org's behave as under ``off``.
- ``all`` holds every lease.

A lease that isn't held has an id that says so (`unheld_lease_id`). Its
holder doesn't renew it, releasing it takes no call, and every database
manager answers a renewal or release of one as granted, whatever its own
setting. So processes can disagree about the setting for a while, as during a
rollout, without any work failing:
- a process set to ``off`` names its leases unheld (`new_unheld_lease_id`),
  and no database manager holds a lease so named;
- a database manager decides for every other lease by its own setting.
"""

import logging
from uuid import uuid4

from backend.util.settings import LiveLeaseMode, Settings

logger = logging.getLogger(__name__)

UNHELD_PREFIX = "unheld:"

settings = Settings()


def live_lease_mode() -> LiveLeaseMode:
    return settings.config.live_leases


def log_live_lease_mode(service_name: str) -> None:
    """Says, as a service starts, which leases it holds or asks for, and
    whether ``LIVE_LEASES`` was set for it. Every service says it, so a
    rollout can find one the setting missed: left on the default, a service
    names its leases unheld, and a database manager grants every lease
    unheld, whatever the others are set to."""
    mode = live_lease_mode().value
    if "live_leases" in settings.config.model_fields_set:
        logger.info(f"[{service_name}] Live leases: {mode} (LIVE_LEASES)")
    else:
        logger.info(f"[{service_name}] Live leases: {mode}; LIVE_LEASES is not set")


def leases_off() -> bool:
    return live_lease_mode() is LiveLeaseMode.OFF


def is_unheld(lease_id: str) -> bool:
    return lease_id.startswith(UNHELD_PREFIX)


def new_unheld_lease_id() -> str:
    return UNHELD_PREFIX + str(uuid4())


def unheld_lease_id(lease_id: str | None) -> str:
    """The id of a lease granted without being held, under the name its
    caller gave (a retried acquire gets the same answer). It names no holder,
    so a call about it may go to any database manager."""
    if lease_id is None:
        return new_unheld_lease_id()
    if is_unheld(lease_id):
        return lease_id
    return UNHELD_PREFIX + lease_id.partition("@")[0]
