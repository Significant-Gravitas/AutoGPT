import asyncio
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextvars import Context
from time import monotonic
from types import ModuleType
from typing import TYPE_CHECKING, TypeVar

from backend.data import db
from backend.data.acting_for import forget_acting_for
from backend.data.tenancy import ResourceAccess, context_without_live_tenancy_scopes
from backend.util import clients
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import NotFoundError
from backend.util.rpc_metrics import answering_attempt

if TYPE_CHECKING:
    from backend.data.db_manager import DatabaseManagerAsyncClient

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=ModuleType)


ACCESS_CONFIRMATION_WINDOW_SECONDS = 10.0
"""How long work under an access guard goes on through checks that fail rather
than answer: access confirmed within this long, or the work stops. An answer
that access is gone stops it at once."""


class LiveResourceAccessRevoked(RuntimeError):
    pass


class LiveResourceAccessUnconfirmed(LiveResourceAccessRevoked):
    """A guard's check got no answer, as when the database manager is out of
    reach: no sign yet that the access is gone."""


T = TypeVar("T")


class _LiveGuard(ABC):
    """Runs work while checks, one every `check_interval`, say it may go on.
    A check that says otherwise stops the work, and so does none answering
    for `unanswered_grace_seconds`."""

    check_interval: float
    unanswered_grace_seconds: float
    unanswered_reason: str
    _checked: str
    _heartbeat: asyncio.Task[None] | None = None

    @abstractmethod
    async def validate(self) -> None:
        """Raise unless the work may go on: `LiveResourceAccessUnconfirmed`
        when the check gets no answer, `LiveResourceAccessRevoked` when the
        answer is no."""

    def start_heartbeat(self) -> None:
        """Check from now until `stop_heartbeat`, whether or not anything runs
        under the guard."""
        self._heartbeat = asyncio.create_task(self._check_until_lost())

    def on_loss(self, callback: Callable[[], object]) -> None:
        """Call *callback* once the heartbeat (`start_heartbeat`) finds the
        work may not go on, for a wait no step covers, such as handing a frame
        to a reader."""
        if self._heartbeat is None:
            raise RuntimeError(f"{self._checked} has no heartbeat")
        self._heartbeat.add_done_callback(
            lambda heartbeat: None if heartbeat.cancelled() else callback()
        )

    def raise_if_lost(self) -> None:
        """Raise what the heartbeat (`start_heartbeat`) found, if it has found
        the work may not go on: for work taken up between a step's end and
        the moment an `on_loss` callback could stop it."""
        heartbeat = self._heartbeat
        if heartbeat is not None and heartbeat.done() and not heartbeat.cancelled():
            if (lost := heartbeat.exception()) is not None:
                raise lost

    async def stop_heartbeat(self) -> None:
        heartbeat, self._heartbeat = self._heartbeat, None
        if heartbeat is None:
            return
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        if not heartbeat.cancelled() and (lost := heartbeat.exception()):
            logger.warning(
                "Live %s was lost: %r", self._checked, lost.__cause__ or lost
            )

    async def run(
        self,
        action: Awaitable[T],
        *,
        context: Context | None = None,
        validated: bool = False,
    ) -> T:
        """*action*, checked before it starts and after it ends, and stopped
        once a check fails while it runs. *validated*: the caller has just
        made the check before, so the action starts at once.

        Only the checks while it runs ride out failures to answer
        (`unanswered_grace_seconds`); the one before and the one after are
        made once."""
        return await self._run(action, context, before=not validated, after=True)

    async def run_step(
        self, action: Awaitable[T], *, context: Context | None = None
    ) -> T:
        """One step of a stream the heartbeat watches (`start_heartbeat`),
        stopped once a check fails. A step makes no checks of its own, so a
        stream of many steps costs one check per `check_interval`."""
        return await self._run(action, context, before=False, after=False)

    async def _run(
        self,
        action: Awaitable[T],
        context: Context | None,
        *,
        before: bool,
        after: bool,
    ) -> T:
        start = asyncio.Event()
        action_started = False

        async def run_after_initial_validation() -> T:
            nonlocal action_started
            await start.wait()
            action_started = True
            return await action

        action_task = asyncio.create_task(
            run_after_initial_validation(),
            context=context,
        )
        loss_task = asyncio.create_task(self._wait_for_loss())
        try:
            if before:
                await self.validate()
            elif self._heartbeat is not None and self._heartbeat.done():
                # Lost between steps: stop before this one starts, not after.
                await self._heartbeat
            start.set()
            done, _ = await asyncio.wait(
                (action_task, loss_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if loss_task in done:
                action_task.cancel()
                await asyncio.gather(action_task, return_exceptions=True)
                await loss_task
            result = await action_task
            if after:
                await self.validate()
            return result
        finally:
            if not action_task.done():
                action_task.cancel()
            if not loss_task.done():
                loss_task.cancel()
            await asyncio.gather(action_task, loss_task, return_exceptions=True)
            if not action_started and inspect.iscoroutine(action):
                action.close()

    async def _wait_for_loss(self) -> None:
        if self._heartbeat is None:
            await self._check_until_lost()
        else:
            await asyncio.shield(self._heartbeat)

    async def _check_until_lost(self) -> None:
        """Ends when a check fails, or when it is cancelled, even by a cancel
        a check dropped (`raise_a_dropped_cancel`): whoever stops the checks
        waits for them to end. A check that gets no answer, or hangs, is
        tried again while the last good one was sent within
        `unanswered_grace_seconds`."""
        confirmed = monotonic()
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(self.check_interval)
            sent = monotonic()
            try:
                await self._check(confirmed + self.unanswered_grace_seconds - sent)
            except LiveResourceAccessUnconfirmed as unconfirmed:
                if monotonic() - confirmed >= self.unanswered_grace_seconds:
                    raise
                logger.warning(
                    "Live check of %s failed: %r", self._checked, unconfirmed.__cause__
                )
                continue
            # From when it was sent: the answer was true at some point after
            # that, however long it took to come back.
            confirmed = sent

    async def _check(self, within: float) -> None:
        """One check, given up on as unanswered after *within* seconds, so a
        hung one can't outlast the grace. Not asyncio.wait_for:
        on Python 3.11 it drops a cancel that lands as the check answers, and a
        heartbeat that outlives its cancel leaves stopping it waiting forever."""
        try:
            async with asyncio.timeout(max(within, 0.0)):
                await self.validate()
        except TimeoutError as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc


class LiveResourceAccessGuard(_LiveGuard):
    """Recheck long-running work without reserving a database transaction:
    once a second, stopping the work at the first check that says no. What
    the work writes is checked in the call that writes it
    (`backend.data.acting_for`)."""

    check_interval = 1.0
    unanswered_grace_seconds = ACCESS_CONFIRMATION_WINDOW_SECONDS
    unanswered_reason = "workspace_access_unavailable"

    def __init__(
        self,
        scope_db,
        user_id: str,
        organization_id: str | None,
        team_id: str | None,
        access: ResourceAccess,
    ) -> None:
        self._scope_db = scope_db
        self._scope = (user_id, organization_id, team_id, access)
        self._checked = f"access to {organization_id}/{team_id}"

    async def validate(self) -> None:
        try:
            allowed = await self._scope_db.has_live_resource_access(*self._scope)
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc
        if not allowed:
            raise LiveResourceAccessRevoked("workspace_access_revoked")


class ChatSessionAccessGuard(LiveResourceAccessGuard):
    """Access to one chat: the reader's access to its workspace, and the chat
    still theirs, or one they are in, in that org and team. For a stream or
    read of a chat."""

    def __init__(
        self,
        scope_db,
        session_id: str,
        user_id: str,
        organization_id: str | None,
        team_id: str | None,
        access: ResourceAccess,
        *,
        participants: bool,
    ) -> None:
        super().__init__(scope_db, user_id, organization_id, team_id, access)
        self._chat = (session_id, user_id, organization_id, team_id)
        self._participants = participants
        self._checked = f"access to chat {session_id}"

    async def validate(self) -> None:
        await super().validate()
        try:
            await require_exact_chat_session_scope(
                *self._chat, participants=self._participants
            )
        except LiveResourceAccessRevoked:
            raise
        except NotFoundError as exc:
            raise LiveResourceAccessRevoked("workspace_access_revoked") from exc
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc


class PlatformLinkLost(LiveResourceAccessRevoked):
    """A chat platform link's check answered that the link is no longer its
    owner's (`PlatformLinkOwnerGuard`)."""


class PlatformLinkOwnerGuard(_LiveGuard):
    """Work done through a chat platform link for its owner, such as a
    delivery to the platform, while the link is still theirs: checked once a
    second (*is_owner*), and going on through checks that get no answer for
    `ACCESS_CONFIRMATION_WINDOW_SECONDS`, as an access guard does. An unlink
    waits for nothing; the work stops within a check of it."""

    check_interval = 1.0
    unanswered_grace_seconds = ACCESS_CONFIRMATION_WINDOW_SECONDS
    unanswered_reason = "platform_link_unconfirmed"

    def __init__(self, is_owner: Callable[[], Awaitable[bool]], link: str) -> None:
        self._is_owner = is_owner
        self._checked = f"platform link {link}"

    async def validate(self) -> None:
        try:
            owner = await self._is_owner()
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc
        if not owner:
            raise PlatformLinkLost("platform_link_revoked")


def detached_context() -> Context:
    """This context for work that outlives what started it: without the
    barriers and the request's record held around it
    (`context_without_live_tenancy_scopes`), and without the scope its
    writes were made for (`backend.data.acting_for`), so the work names its
    own. Nor is it the resend of the call it was started in
    (`backend.data.keyed_writes.answering_a_resend`): its writes are first
    sends of their own."""
    context = context_without_live_tenancy_scopes()
    context.run(forget_acting_for)
    context.run(answering_attempt.set, 1)
    return context


async def require_exact_chat_session_scope(
    session_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    participants: bool = False,
) -> None:
    """Raise unless the chat is still *user_id*'s, in this org and team.

    ``participants`` also accepts anyone in a multiplayer chat, for the reads
    and turns they share; what stays its creator's leaves it off.
    """
    session = await chat_db().get_chat_session_metadata(session_id)
    if session is None or (session.organization_id, session.team_id) != (
        organization_id,
        team_id,
    ):
        raise LiveResourceAccessRevoked("workspace_access_revoked")
    if session.user_id == user_id:
        return
    if (
        participants
        and session.is_multiplayer
        and await chat_participants_db().is_chat_participant(session_id, user_id)
    ):
        return
    raise LiveResourceAccessRevoked("workspace_access_revoked")


def db_for(module: M, *, should_retry: bool = True) -> "M | DatabaseManagerAsyncClient":
    """``module``'s database functions, wherever this process can run them.

    The module itself in a process with a Prisma connection, else the database
    manager's RPC client, which offers the functions the manager exposes.
    """
    if db.is_connected():
        return module
    if should_retry:
        # No argument, so every default caller shares one thread-cached client.
        return clients.get_database_manager_async_client()
    return clients.get_database_manager_async_client(should_retry=False)


def auth_session_db():
    from backend.data.auth import session as module

    return db_for(module)


def background_task_db():
    from backend.copilot import background_task_db as module

    return db_for(module)


def chat_db():
    from backend.copilot import db as module

    return db_for(module)


def chat_participants_db():
    from backend.copilot import participants_db as module

    return db_for(module)


def expert_notifications_db():
    from backend.data import expert_notifications as module

    return db_for(module)


def experts_db():
    from backend.api.features.experts import experts_db as module

    return db_for(module)


def team_expert_routines_db():
    if db.is_connected():
        from backend.api.features.experts import team_expert_routines as _routines_db

        routines_db = _routines_db
    else:
        from backend.util.clients import get_database_manager_async_client

        routines_db = get_database_manager_async_client()

    return routines_db


def team_expert_chats_db():
    from backend.api.features.experts import team_expert_chats as module

    return db_for(module)


def expert_kickoff_db():
    from backend.api.features.experts import kickoff as module

    return db_for(module)


def expert_check_db():
    from backend.api.features.experts import experts_db as module

    # One attempt: a database manager from before check_private_expert
    # answers at once that it has no such route, where the retrying
    # client would wait up to five minutes for its replacement. The
    # executor's expert check then reads the expert another way.
    return db_for(module, should_retry=False)


def feedback_prompts_db():
    from backend.data import feedback_prompts as module

    return db_for(module)


def spend_approval_db():
    from backend.api.features.experts import spend_approval as module

    return db_for(module)


def expert_limits_db():
    if db.is_connected():
        from backend.api.features.experts import scheduling as _expert_limits

        expert_limits_db = _expert_limits
    else:
        from backend.util.clients import get_database_manager_async_client

        expert_limits_db = get_database_manager_async_client()

    return expert_limits_db


def graph_db():
    from backend.data import graph as module

    return db_for(module)


def library_db():
    from backend.api.features.library import db as module

    return db_for(module)


def store_db():
    from backend.api.features.store import db as module

    return db_for(module)


def triggers_db():
    from backend.api.features.library import triggers as module

    return db_for(module)


def run_sharing_db():
    if db.is_connected():
        from backend.api.features.graph_executions import sharing as _sharing

        run_sharing_db = _sharing
    else:
        from backend.util.clients import get_database_manager_async_client

        run_sharing_db = get_database_manager_async_client()

    return run_sharing_db


def search():
    from backend.api.features.search import hybrid_search as module

    return db_for(module)


def embeddings_db():
    from backend.api.features.search import embeddings as module

    return db_for(module)


def execution_db():
    from backend.data import execution as module

    return db_for(module)


def user_db():
    from backend.data import user as module

    return db_for(module)


def memory_schedule_db():
    from backend.data import memory_schedule as module

    return db_for(module)


def understanding_db():
    from backend.data import understanding as module

    return db_for(module)


def company_profile_db(should_retry: bool = True):
    if db.is_connected():
        from backend.data import company_profile as _company_profile_db

        company_profile_db = _company_profile_db
    else:
        from backend.util.clients import get_database_manager_async_client

        company_profile_db = get_database_manager_async_client(
            should_retry=should_retry
        )

    return company_profile_db


def workspace_db():
    from backend.data import workspace as module

    return db_for(module)


def workspace_folder_db():
    from backend.data import workspace_folder as module

    return db_for(module)


def skill_db():
    """Marketplace skill listings: active versions and packages, read by the
    copy reconcile in copilot.tools.skills."""
    from backend.api.features.store import skill_db as module

    return db_for(module)


def workspace_skill_db():
    from backend.data import workspace_skill as module

    return db_for(module)


def review_db():
    from backend.data import human_review as module

    return db_for(module)


def org_access_db():
    from backend.data import org_access as module

    return db_for(module)


def shared_credential_access_db():
    from backend.data import shared_credential_access as module

    return db_for(module)


def team_expert_connections_db(should_retry: bool = True):
    from backend.data import team_expert_connections as module

    return db_for(module, should_retry=should_retry)


def org_plan_db():
    from backend.data import org_plan as module

    return db_for(module)


def auth_ip_events_db():
    from backend.data import auth_ip_events as module

    return db_for(module)


def credit_db():
    from backend.data import db_manager as module

    return db_for(module)


def platform_cost_db():
    from backend.data import platform_cost as module

    return db_for(module)


def activity_event_db():
    from backend.data import activity_event as module

    return db_for(module)


def orgs_db():
    from backend.api.features.orgs import db as module

    return db_for(module)


def platform_linking_db():
    from backend.platform_linking import db as module

    return db_for(module)


def bot_analytics_db():
    from backend.data import bot_analytics as module

    return db_for(module)


def skill_learning_db():
    from backend.data import skill_learning as module

    return db_for(module)


def skill_reviews_db():
    from backend.data import skill_reviews as module

    return db_for(module)


def skill_publication_db():
    from backend.data import skill_publication as module

    return db_for(module)


def skill_use_db():
    from backend.data import skill_use as module

    return db_for(module)


def skill_deletion_db():
    from backend.data import skill_deletion as module

    return db_for(module)


def skill_versions_db():
    from backend.data import skill_versions as module

    return db_for(module)


def bot_installs_db():
    from backend.data import bot_installs as module

    return db_for(module)


def dream_db():
    from backend.data import dream_pass as module

    # The dream record is written under a short deadline that already
    # covers retrying (copilot/dream/store.py); a retrying client would
    # only keep going on a request the deadline has given up on.
    return db_for(module, should_retry=False)


def pro_activation_db():
    from backend.data import pro_activation as module

    return db_for(module)


def cookie_consent_db():
    from backend.data import cookie_consent as module

    # Fail fast: the trial events read this inline in Stripe's webhook, and a
    # read that fails sends false (notifications/trial.py).
    return db_for(module, should_retry=False)


def posthog_lifecycle_db():
    from backend.data import posthog_lifecycle_sync as module

    # Best-effort and asked for after the work is queued: fail fast.
    return db_for(module, should_retry=False)


def memory_db():
    from backend.data import memory_scope as module

    return db_for(module)


def scheduled_chats_db():
    from backend.copilot.scheduled_chats import forget as module

    return db_for(module)
