"""The steps that stop the account's work again, cancel its own and its sole
orgs' plans and remove its memory: dry runs only read, applies reuse the
platform's own functions, and an account with nothing left is a no-op."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import AccountDeletionSource

from backend.copilot.graphiti.scope import MemoryScope
from backend.data.account_erasure import memory, subscriptions, work
from backend.data.account_erasure.models import StepStatus, Subject
from backend.data.account_erasure.sole_orgs import MemberActiveAgainError

USER_ID = "3f0b8c1e-4c2a-4f7e-9a51-0c6f2d8e1a77"
# Its memory in an organization: a scope of its own, named by the registry.
ORG_SCOPE = MemoryScope.build(USER_ID, None, "org-1")
SUBJECT = Subject(
    user_id=USER_ID,
    has_user_row=True,
    has_auth_identity=True,
    request_source=AccountDeletionSource.SETTINGS,
)


@pytest.fixture
def work_calls(monkeypatch):
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="s1"), SimpleNamespace(id="s2")]
    )
    scheduler.remove_scope_memory_jobs = AsyncMock(
        side_effect=lambda scope: [f"job_{scope.scope_key}"]
    )
    monkeypatch.setattr(work, "get_scheduler_client", lambda: scheduler)
    runs = AsyncMock(return_value=1)
    monkeypatch.setattr(work.execution_db, "get_graph_executions_count", runs)

    async def stop_everything(user_id):
        scheduler.get_execution_schedules.return_value = []

    stop = AsyncMock(side_effect=stop_everything)
    monkeypatch.setattr(work, "stop_user_work", stop)
    return SimpleNamespace(scheduler=scheduler, runs=runs, stop=stop)


@pytest.mark.asyncio
async def test_a_work_dry_run_only_counts(work_calls):
    report = await work.stop_work(SUBJECT, dry_run=True)

    assert report.counts == {"schedules": 2, "unfinished_runs": 1}
    # The apply ends a run paused for a review too, so the count includes it.
    assert (
        work.execution_db.ExecutionStatus.REVIEW
        in work_calls.runs.await_args.kwargs["statuses"]
    )
    assert work_calls.scheduler.get_execution_schedules.await_args.kwargs[
        "include_paused"
    ]
    work_calls.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_apply_reruns_the_close_steps_work_stop(work_calls):
    """`stop_user_work` (SECRT-2877) does the stopping: every schedule and
    system cron, the triggers, chat links, AutoPilot turns and runs."""
    report = await work.stop_work(SUBJECT, dry_run=False)

    work_calls.stop.assert_awaited_once_with(USER_ID)
    assert report.status == StepStatus.DONE


@pytest.mark.asyncio
async def test_a_schedule_the_rerun_could_not_stop_fails_the_step(work_calls):
    """stop_user_work never raises, so a scheduler it couldn't reach would
    pass unnoticed; the schedules still listed afterwards fail the step for
    the next run to retry, before the workflows go."""
    work_calls.stop.side_effect = None

    with pytest.raises(RuntimeError):
        await work.stop_work(SUBJECT, dry_run=False)


@pytest.mark.asyncio
async def test_the_apply_removes_the_memory_crons_of_the_account_and_its_experts(
    work_calls,
):
    """Closing leaves them registered so they resume if the account is kept;
    once it is erased nothing would ever remove them."""
    with_experts = SUBJECT.model_copy(update={"expert_ids": ["x1", "x2"]})

    report = await work.stop_work(with_experts, dry_run=False)

    scopes = [
        call.kwargs["scope"]
        for call in work_calls.scheduler.remove_scope_memory_jobs.await_args_list
    ]
    assert [(s.owner_user_id, s.expert_id) for s in scopes] == [
        (USER_ID, None),
        (USER_ID, "x1"),
        (USER_ID, "x2"),
    ]
    assert report.counts == {"memory_crons": 3}


@pytest.mark.asyncio
async def test_the_apply_removes_the_memory_crons_of_its_scopes_in_orgs_too(
    work_calls,
):
    in_an_org = SUBJECT.model_copy(update={"memory_scopes": [ORG_SCOPE]})

    report = await work.stop_work(in_an_org, dry_run=False)

    scopes = [
        call.kwargs["scope"]
        for call in work_calls.scheduler.remove_scope_memory_jobs.await_args_list
    ]
    assert [s.scope_key for s in scopes] == [
        MemoryScope.for_user(USER_ID).scope_key,
        ORG_SCOPE.scope_key,
    ]
    assert report.counts == {"memory_crons": 2}


@pytest.mark.asyncio
async def test_an_unreachable_scheduler_fails_the_work_step(work_calls):
    """The erasure stops while the expert IDs naming the crons are known."""
    work_calls.scheduler.remove_scope_memory_jobs.side_effect = ConnectionError()

    with pytest.raises(ConnectionError):
        await work.stop_work(SUBJECT, dry_run=False)


@pytest.mark.asyncio
async def test_a_work_dry_run_removes_no_cron(work_calls):
    await work.stop_work(SUBJECT, dry_run=True)

    work_calls.scheduler.remove_scope_memory_jobs.assert_not_awaited()


@pytest.fixture
def stripe_configured(monkeypatch):
    monkeypatch.setattr(
        subscriptions,
        "Settings",
        lambda: SimpleNamespace(secrets=SimpleNamespace(stripe_api_key="sk_test")),
    )


@pytest.mark.asyncio
async def test_subscriptions_are_cancelled_now_like_closing_does(
    monkeypatch, stripe_configured
):
    expire = AsyncMock()
    cancel = AsyncMock(return_value=1)
    monkeypatch.setattr(subscriptions, "expire_all_open_checkouts", expire)
    monkeypatch.setattr(subscriptions, "_cancel_customer_subscriptions", cancel)
    subject = SUBJECT.model_copy(update={"stripe_customer_ids": ["cus_a", "cus_b"]})

    report = await subscriptions.cancel_subscriptions(subject, dry_run=False)

    assert [c.args[0] for c in expire.await_args_list] == ["cus_a", "cus_b"]
    assert [c.args[0] for c in cancel.await_args_list] == ["cus_a", "cus_b"]
    for call in cancel.await_args_list:
        # Passed explicitly, so a change to the helper's default can't turn
        # this into a cancellation at period end.
        assert call.kwargs["at_period_end"] is False
        assert call.kwargs["cancellation_comment"] == "autogpt:account_deleted"
        assert call.kwargs["statuses"] == subscriptions._ACCOUNT_DELETION_STATUSES
    assert report.counts == {"subscriptions": 2}


@pytest.mark.asyncio
async def test_no_subscription_is_cancelled_once_a_sole_org_has_another_member(
    monkeypatch, stripe_configured
):
    """The orgs' subscriptions end only while those orgs still go with the
    account: someone active in one again stops the step before any
    Checkout is expired or subscription cancelled."""
    expire, cancel = AsyncMock(), AsyncMock(return_value=1)
    monkeypatch.setattr(subscriptions, "expire_all_open_checkouts", expire)
    monkeypatch.setattr(subscriptions, "_cancel_customer_subscriptions", cancel)
    check = AsyncMock(side_effect=MemberActiveAgainError())
    monkeypatch.setattr(subscriptions, "check_sole_orgs", check)
    subject = SUBJECT.model_copy(
        update={"stripe_customer_ids": ["cus_a", "cus_org"], "sole_org_ids": ["o1"]}
    )

    with pytest.raises(MemberActiveAgainError):
        await subscriptions.cancel_subscriptions(subject, dry_run=False)

    check.assert_awaited_once_with(subject)
    expire.assert_not_awaited()
    cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_subscriptions_dry_run_only_counts(monkeypatch, stripe_configured):
    cancel = AsyncMock()
    monkeypatch.setattr(subscriptions, "_cancel_customer_subscriptions", cancel)
    monkeypatch.setattr(subscriptions, "_count_cancellable", AsyncMock(return_value=1))
    subject = SUBJECT.model_copy(update={"stripe_customer_ids": ["cus_a"]})

    report = await subscriptions.cancel_subscriptions(subject, dry_run=True)

    cancel.assert_not_awaited()
    assert report.counts == {"subscriptions": 1}


@pytest.mark.asyncio
async def test_no_customer_is_a_no_op(monkeypatch):
    cancel = AsyncMock()
    monkeypatch.setattr(subscriptions, "_cancel_customer_subscriptions", cancel)

    report = await subscriptions.cancel_subscriptions(SUBJECT, dry_run=False)

    cancel.assert_not_awaited()
    assert report.counts == {"subscriptions": 0}


class FakeFalkor:
    def __init__(self, graphs: list[str]):
        self.graphs = graphs
        self.deleted: list[str] = []
        self.closed = False

    async def list_graphs(self) -> list[str]:
        return list(self.graphs)

    def select_graph(self, name: str):
        graph = MagicMock()

        async def delete():
            self.deleted.append(name)

        graph.delete = delete
        return graph

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_only_the_accounts_memory_graphs_are_deleted(monkeypatch):
    """Its own, its experts', and its memory in organizations."""
    subject = SUBJECT.model_copy(
        update={"expert_ids": ["expert-1"], "memory_scopes": [ORG_SCOPE]}
    )
    expert_graph = memory.derive_memory_group_id(USER_ID, "expert-1")
    falkor = FakeFalkor(
        [f"user_{USER_ID}", expert_graph, ORG_SCOPE.group_id, "user_someone-else"]
    )
    monkeypatch.setattr(memory, "new_falkordb_client", lambda: falkor)
    monkeypatch.setattr(memory, "evict_client", AsyncMock())

    dry = await memory.delete_memory(subject, dry_run=True)
    assert falkor.deleted == []
    report = await memory.delete_memory(subject, dry_run=False)

    assert dry.counts == {"memory_graphs": 3}
    assert sorted(falkor.deleted) == sorted(
        [f"user_{USER_ID}", expert_graph, ORG_SCOPE.group_id]
    )
    assert falkor.closed
    assert report.status == StepStatus.DONE


@pytest.fixture
def falkordb_at(monkeypatch):
    def configure(host: str):
        monkeypatch.setattr(
            memory,
            "graphiti_config",
            SimpleNamespace(
                falkordb_host=host, falkordb_port=6379, falkordb_password=""
            ),
        )

    return configure


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["", "  "])
async def test_memory_is_skipped_on_a_stack_without_falkordb(
    monkeypatch, falkordb_at, host
):
    falkordb_at(host)
    connect = MagicMock()
    monkeypatch.setattr(memory, "new_falkordb_client", connect)

    report = await memory.delete_memory(SUBJECT, dry_run=False)

    assert report.status == StepStatus.SKIPPED
    assert "GRAPHITI_FALKORDB_HOST" in report.note
    connect.assert_not_called()


@pytest.mark.asyncio
async def test_an_unreachable_falkordb_fails_the_step(monkeypatch, falkordb_at):
    """Configured but down is not "not configured": the step raises, so the
    routine reports it failed and stops before the account's rows go."""
    falkordb_at("falkordb.internal")
    falkor = FakeFalkor([])
    falkor.list_graphs = AsyncMock(side_effect=ConnectionError("refused"))
    monkeypatch.setattr(memory, "new_falkordb_client", lambda: falkor)

    with pytest.raises(ConnectionError):
        await memory.delete_memory(SUBJECT, dry_run=False)

    assert falkor.closed
