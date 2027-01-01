"""Account erasure for tests: they clean up the accounts they make with it,
and read back what it leaves."""

from types import SimpleNamespace

import pytest
from e2b import SandboxException, SandboxQuery, SandboxState
from e2b.exceptions import SandboxNotFoundException

from backend.data.account_erasure import computers
from backend.data.account_erasure.models import Subject
from backend.data.account_erasure.preflight import load_subject
from backend.data.account_erasure.routine import erasure_steps
from backend.data.account_erasure.shared_agents import plan_transfer

# The erasure's steps that change only this database's rows. The others reach
# another service (the scheduler, email, Stripe, the buckets, E2B, FalkorDB,
# MailerLite, PostHog), keep a ban record or record the request;
# `routine_test` names each of them, so a new step is one or the other.
ROW_STEPS = frozenset({"other_members", "shared_agents", "marketplace", "database"})


class FakeE2B:
    """E2B's list of sandboxes, two to a page, and its kill, for the erasure."""

    # Lists every computer there is, whatever it was asked for.
    lists_everything = False

    def __init__(self) -> None:
        self.boxes: dict[str, tuple[SandboxState, dict[str, str]]] = {}
        self.down = False
        # Those `kill` fails for, and those only one key's team has.
        self.stuck: set[str] = set()
        self.only_under: dict[str, str] = {}

    @classmethod
    def install(
        cls,
        monkeypatch: pytest.MonkeyPatch,
        *,
        key: str = "key",
        steps_key: str | None = None,
    ) -> "FakeE2B":
        """*steps_key* is the workflow steps' key, where it isn't the chats'."""
        fake = cls()
        monkeypatch.setattr(computers, "AsyncSandbox", fake)
        monkeypatch.setattr(
            computers, "ChatConfig", lambda: SimpleNamespace(e2b_api_key=key)
        )
        monkeypatch.setattr(
            computers,
            "Settings",
            lambda: SimpleNamespace(
                secrets=SimpleNamespace(
                    e2b_api_key=key if steps_key is None else steps_key
                )
            ),
        )
        return fake

    def list(self, *, query: SandboxQuery, api_key: str) -> "FakeE2BPages":
        return FakeE2BPages(self, query, api_key)

    async def get_info(self, sandbox_id: str, *, api_key: str) -> SimpleNamespace:
        self.refuse_when_down()
        if sandbox_id not in self.boxes:
            raise SandboxNotFoundException(f"No sandbox {sandbox_id}")
        if self.only_under.get(sandbox_id) not in (None, api_key):
            raise SandboxException("403: this key is refused")
        return SimpleNamespace(
            sandbox_id=sandbox_id, metadata=self.boxes[sandbox_id][1]
        )

    async def kill(self, sandbox_id: str, *, api_key: str) -> bool:
        self.refuse_when_down()
        if sandbox_id in self.stuck or self.only_under.get(sandbox_id) not in (
            None,
            api_key,
        ):
            raise ConnectionError(f"E2B could not end {sandbox_id}")
        return self.boxes.pop(sandbox_id, None) is not None

    def refuse_when_down(self) -> None:
        if self.down:
            raise ConnectionError("E2B is down")


class FakeE2BPages:
    def __init__(self, e2b: FakeE2B, query: SandboxQuery, api_key: str) -> None:
        wanted = (query.metadata or {}).items()
        self.has_next = True
        self._e2b = e2b
        self._left = [
            SimpleNamespace(sandbox_id=box, metadata=metadata)
            for box, (state, metadata) in e2b.boxes.items()
            if e2b.only_under.get(box) in (None, api_key)
            and (
                e2b.lists_everything
                or (state in (query.state or []) and wanted <= metadata.items())
            )
        ]

    async def next_items(self) -> list[SimpleNamespace]:
        self._e2b.refuse_when_down()
        page, self._left = self._left[:2], self._left[2:]
        self.has_next = bool(self._left)
        return page


async def erase_account_rows(user_id: str) -> Subject:
    """What erasing *user_id* hands over and deletes in the database: the
    erasure's row steps (`ROW_STEPS`), in the order the routine runs them
    (`routine.erasure_steps`)."""
    subject = await load_subject(user_id)
    plan = await plan_transfer(user_id, leaving=subject.sole_org_ids)
    subject.shared_graph_ids = plan.graph_ids
    subject.kept_listing_ids = plan.listing_ids
    for name, step in erasure_steps():
        if name in ROW_STEPS:
            await step(subject, dry_run=False)
    return subject
