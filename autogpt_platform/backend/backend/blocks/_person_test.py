"""An expert a team owns runs only a step that says it does nothing with one
person's own things."""

import logging

import pytest

from backend.blocks import _person
from backend.blocks._base import AnyBlockSchema
from backend.blocks._person import PersonUse, refusal_for_a_teams_expert
from backend.blocks.basic import StoreValueBlock
from backend.blocks.llm import AITextGeneratorBlock
from backend.blocks.system.library_operations import ListLibraryAgentsBlock
from backend.data.execution import ExecutionContext
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.util.exceptions import BlockExecutionError

ACTOR = TeamExpertActor(
    expert_id="expert", organization_id="org", team_id="team", user_id="member"
)


@pytest.mark.parametrize(
    ("block", "says", "refused"),
    [
        (ListLibraryAgentsBlock, PersonUse.THEIR_ACCOUNT, True),
        (AITextGeneratorBlock, PersonUse.NOTHING_OF_THEIRS, False),
        # It says nothing, whatever its source shows.
        (AITextGeneratorBlock, None, True),
        (StoreValueBlock, PersonUse.CANT_TELL, False),
        # The list says it for those there were before a block had to.
        (StoreValueBlock, None, False),
    ],
)
def test_who_says_what(
    block: type[AnyBlockSchema],
    says: PersonUse | None,
    refused: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(block, "person_use", says)
    assert (refusal_for_a_teams_expert(block()) is not None) is refused


def test_a_new_block_that_says_nothing_is_refused_by_name_and_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class SomethingNewBlock(StoreValueBlock):
        pass

    _person._log_undeclared.cache_clear()
    with caplog.at_level(logging.WARNING, logger="backend.blocks._person"):
        refusal = refusal_for_a_teams_expert(SomethingNewBlock())
        assert refusal_for_a_teams_expert(SomethingNewBlock()) == refusal
        refusal_for_a_teams_expert(ListLibraryAgentsBlock())
    [logged] = caplog.messages
    assert "SomethingNewBlock" in logged and "person_use" in logged
    assert refusal is not None
    assert '"Something New"' in refusal and "doesn't say yet" in refusal


def test_what_a_block_says_isnt_said_for_one_derived_from_it() -> None:
    class ReadsMoreBlock(AITextGeneratorBlock):
        pass

    assert refusal_for_a_teams_expert(AITextGeneratorBlock()) is None
    assert "doesn't say yet" in str(refusal_for_a_teams_expert(ReadsMoreBlock()))


def test_a_kind_of_use_this_does_not_know_never_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_person, "declared_use", lambda _: "a new kind")
    with pytest.raises(AssertionError):
        refusal_for_a_teams_expert(StoreValueBlock())


@pytest.mark.asyncio
async def test_it_is_refused_wherever_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """`execute` is where a chat, a workflow and a step inside a step meet."""
    reached = []

    async def listed(*_: object, **__: object) -> dict[str, object]:
        reached.append(1)
        return {"agents": [], "total": 0, "page": 1, "total_pages": 0}

    block = ListLibraryAgentsBlock()
    monkeypatch.setattr(block, "_list_library_agents", listed)

    async def run() -> list[str]:
        ran = block.execute(
            {}, user_id="member", execution_context=ExecutionContext(user_id="member")
        )
        return [name async for name, _ in ran]

    with acting_as(ACTOR), pytest.raises(BlockExecutionError, match="team owns"):
        await run()
    assert not reached
    await run()
    assert reached
