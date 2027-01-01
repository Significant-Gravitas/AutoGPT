"""Handing on a routine of a team's expert: one colleague is asked, and it is theirs
once they agree. Through the real app and Postgres."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest

from backend.api.features.experts import team_routine_hand_over
from backend.api.features.experts.team_routine_hand_over import (
    HAND_OVER,
    asked_to_take_over,
)
from backend.api.request_path.conftest import LOCK_WAIT, Account
from backend.api.request_path.team_expert_attention_test import (
    _manages,
    _needs,
    _second_manager,
)
from backend.api.request_path.team_expert_routines_test import _every_member_manages
from backend.api.request_path.team_routine_turns_test import (
    Scene,
    _on,
    chats_on,
    organizations_on,
    scene,
)
from backend.data.account_erasure import database
from backend.data.account_erasure.models import Subject
from backend.data.checked_writes_test_support import sessions_waiting_behind
from backend.data.db import prisma as db
from backend.data.db import query_raw_with_schema, transaction
from backend.data.tenancy import lock_live_org_membership_scopes, lock_live_team_scope
from backend.util.json import SafeJson

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]


async def test_it_changes_hands_once_the_colleague_agrees(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    asked = await _ask(api, scene, routine, second)
    assert asked.status_code == 200, asked.text
    question = asked.json()["hand_over"]
    assert (question["state"], question["asked_user_id"]) == ("open", second.user_id)

    # Until then it runs as before, for the one who asked.
    seen = await _seen(api, scene, routine, scene.lead)
    assert seen["hand_over"] == question
    assert seen["responsible_user_id"] == scene.lead.user_id
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row == routine
    # Told to those two alone, though the member manages the experts as well.
    assert (await _seen(api, scene, routine, second))["hand_over"] == question
    for person in (scene.member, scene.owner):
        assert (await _seen(api, scene, routine, person))["hand_over"] is None
        assert await _needs(api, scene, person) == []
    assert await _needs(api, scene, scene.lead) == []

    [item] = await _needs(api, scene, second)
    assert item["title"].endswith("wants to hand you “Digest”")
    action = item["team_expert"]
    assert (action["action"], action["routine_id"]) == ("take_over", routine.id)
    assert action["hand_over"]["id"] == question["id"]
    assert action["hand_over"]["crons"] == routine.crons

    # Another colleague's yes is none.
    late = await _agree(api, scene, routine, scene.member, question["id"])
    assert late.status_code == 409
    agreed = await _agree(api, scene, routine, second, question["id"])
    assert agreed.status_code == 200, agreed.text
    assert agreed.json()["routine"]["responsible_user_id"] == second.user_id
    for person in (scene.lead, second):
        seen = await _seen(api, scene, routine, person)
        assert seen["hand_over"] is None
        assert seen["responsible_user_id"] == second.user_id
    assert await _needs(api, scene, second) == []
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row.nextRunAt == routine.nextRunAt
    assert await _steps(routine) == ["ASKED", "AGREED"]


async def test_a_question_taken_back_is_taken_back(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    shown = await _seen(api, scene, routine, second)

    # Only by the one who asked.
    refused = await _end(api, scene, routine, second, question, "take-back")
    assert refused.status_code == 409
    for _ in range(2):  # Also sent twice.
        back = await _end(api, scene, routine, scene.lead, question, "take-back")
        assert back.status_code == 200, back.text
    assert await _needs(api, scene, second) == []
    assert (await _seen(api, scene, routine, scene.lead))["hand_over"] is None

    # The colleague's dialog is still open, and the routine itself is unchanged.
    late = await _agree(api, scene, routine, second, question, shown["version"])
    assert late.status_code == 409
    assert late.json()["code"] == "routine_changed"
    assert late.json()["routine"]["version"] == shown["version"]
    assert late.json()["routine"]["hand_over"] is None
    late = await _end(api, scene, routine, second, question, "decline")
    assert late.status_code == 409
    assert await _responsible(routine) == scene.lead.user_id
    assert await _steps(routine) == ["ASKED", "TAKEN_BACK"]

    # The next question is another one.
    again = await _asked(api, scene, routine, second)
    assert again != question
    assert (await _agree(api, scene, routine, second, question)).status_code == 409
    assert (await _agree(api, scene, routine, second, again)).status_code == 200


async def test_the_one_who_asked_reads_a_no_until_they_ask_again(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    for person in (scene.lead, scene.member):
        refused = await _end(api, scene, routine, person, question, "decline")
        assert refused.status_code == 409
    for _ in range(2):
        no = await _end(api, scene, routine, second, question, "decline")
        assert no.status_code == 200, no.text

    said = (await _seen(api, scene, routine, scene.lead))["hand_over"]
    assert (said["state"], said["asked_user_id"]) == ("declined", second.user_id)
    for person in (second, scene.member):
        assert (await _seen(api, scene, routine, person))["hand_over"] is None
    assert await _needs(api, scene, second) == []
    assert (await _agree(api, scene, routine, second, question)).status_code == 409
    assert await _responsible(routine) == scene.lead.user_id

    # A new name leaves it standing. Somebody else being asked doesn't.
    await _change(api, scene, routine, scene.lead, {"title": "Weekly digest"})
    said = (await _seen(api, scene, routine, scene.lead))["hand_over"]
    assert said["state"] == "declined"
    await _asked(api, scene, routine, scene.member)
    said = (await _seen(api, scene, routine, scene.lead))["hand_over"]
    assert (said["state"], said["asked_user_id"]) == ("open", scene.member.user_id)


async def test_a_no_doesnt_come_back_with_the_routine(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    await _end(api, scene, routine, second, question, "decline")

    # A change to one that is on moves who is responsible, and leaves it on.
    for person in (scene.member, scene.lead):
        await _change(api, scene, routine, person, {"prompt": f"For {person.user_id}."})
        assert await _responsible(routine) == person.user_id
        assert (await _seen(api, scene, routine, person))["hand_over"] is None


@pytest.mark.parametrize(
    "ends",
    ["renamed", "changed and back", "off and on", "removed", "taken", "archived"],
)
async def test_a_question_ends_with_what_it_was_about(
    api: httpx.AsyncClient, scene: Scene, ends: str
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    path = _path(scene, routine)
    headers = scene.headers(scene.lead)
    if ends == "renamed":
        await _change(api, scene, routine, scene.lead, {"title": "Weekly digest"})
    elif ends == "changed and back":
        for title in ("Weekly digest", routine.title):
            await _change(api, scene, routine, scene.lead, {"title": title})
    elif ends == "off and on":
        await api.post(f"{path}/disable", headers=headers)
        on = await api.post(f"{path}/enable", headers=headers)
        assert on.json()["routine"]["responsible_user_id"] == scene.lead.user_id
    elif ends == "removed":
        assert (await api.delete(path, headers=headers)).status_code == 204
    elif ends == "taken":
        taken = await api.post(f"{path}/enable", headers=scene.headers(scene.member))
        assert taken.status_code == 200, taken.text
    else:
        gone = await api.delete(scene.experts(f"/{routine.expertId}"), headers=headers)
        assert gone.status_code == 204, gone.text

    assert await _needs(api, scene, second) == []
    late = await _agree(api, scene, routine, second, question)
    assert late.status_code == (404 if ends in ("removed", "archived") else 409)
    if ends in ("removed", "archived"):
        return
    for person in (scene.lead, second):
        assert (await _seen(api, scene, routine, person))["hand_over"] is None
    if ends != "taken":
        assert await _responsible(routine) == scene.lead.user_id


async def test_home_says_who_asks(api: httpx.AsyncClient, scene: Scene) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    await _asked(api, scene, routine, second)

    async def title(**names: str) -> str:
        for person, name in names.items():
            await db.user.update(
                where={"id": getattr(scene, person).user_id}, data={"name": name}
            )
        [item] = await _needs(api, scene, second)
        return item["title"].split(" wants to ")[0]

    assert await title(lead="Nina Rivera", member="Ninette Shaw") == "Nina"
    assert await title(member="nina Shaw") == "Nina Rivera"
    assert await title(member="Grace Kim", lead="") == "Someone"


async def test_switching_on_what_is_on_leaves_the_question(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    headers = scene.headers(scene.lead)
    await api.post(f"{_path(scene, routine)}/enable", headers=headers)
    assert (await _agree(api, scene, routine, second, question)).status_code == 200


async def test_a_pause_after_failures_ends_it_also_once_it_is_resumed(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    await _set(routine, enabledAt=None)
    assert await _needs(api, scene, second) == []
    await _set(routine, enabledAt=datetime.now(UTC))
    assert await _needs(api, scene, second) == []
    assert (await _agree(api, scene, routine, second, question)).status_code == 409


async def test_a_colleague_who_cant_take_it_any_more(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    await _only_admins_manage(scene)
    await _manages(scene, second, False)

    said = (await _seen(api, scene, routine, scene.lead))["hand_over"]
    assert (said["state"], said["asked_user_id"]) == ("cannot", second.user_id)
    assert (await _seen(api, scene, routine, second))["hand_over"] is None
    assert await _needs(api, scene, second) == []
    assert (await _agree(api, scene, routine, second, question)).status_code == 403
    assert await _responsible(routine) == scene.lead.user_id

    # Somebody else can be asked, without taking the first question back.
    await _every_member_manages(scene)
    await db.teammember.delete(
        where={
            "teamId_userId": {"teamId": scene.squad, "userId": second.user_id},
        }
    )
    await _asked(api, scene, routine, scene.member)


async def test_whoever_asked_may_not_ask_any_more(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    await _manages(scene, scene.lead, False)

    # Nobody is responsible then, which everybody who manages them reads.
    [item] = await _needs(api, scene, second)
    assert item["title"] == "“Digest” needs someone responsible"
    assert item["team_expert"]["hand_over"] is None
    assert (await _seen(api, scene, routine, second))["hand_over"] is None
    assert (await _agree(api, scene, routine, second, question)).status_code == 409
    taken = await api.post(
        f"{_path(scene, routine)}/enable", headers=scene.headers(second)
    )
    assert taken.status_code == 200, taken.text


async def test_the_one_who_asked_loses_the_right_in_the_moment_of_the_yes(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    async with asyncio.timeout(LOCK_WAIT):
        async with transaction() as tx:
            # As a change to somebody's role takes them.
            await lock_live_org_membership_scopes(
                tx, scene.org_id, [scene.lead.user_id]
            )
            await lock_live_team_scope(tx, scene.squad)
            agreeing = asyncio.create_task(
                _agree(api, scene, routine, second, question)
            )
            while not await sessions_waiting_behind(tx):
                await asyncio.sleep(0.02)
            await tx.teammember.update(
                where={
                    "teamId_userId": {
                        "teamId": scene.squad,
                        "userId": scene.lead.user_id,
                    }
                },
                data={"isAdmin": False},
            )
        late = await agreeing
    assert late.status_code == 409, late.text
    assert await _responsible(routine) == scene.lead.user_id
    assert await _steps(routine) == ["ASKED"]


@pytest.mark.parametrize("other", ["take-back", "decline", "agree"])
async def test_of_two_at_once_the_first_wins(
    api: httpx.AsyncClient, scene: Scene, other: str
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    person = scene.lead if other == "take-back" else second
    answers = await asyncio.gather(
        _agree(api, scene, routine, second, question),
        (
            _agree(api, scene, routine, second, question)
            if other == "agree"
            else _end(api, scene, routine, person, question, other)
        ),
    )
    assert sorted(each.status_code for each in answers) == [200, 409]
    steps = await _steps(routine)
    assert len(steps) == 2
    theirs = second if steps[1] == "AGREED" else scene.lead
    assert await _responsible(routine) == theirs.user_id


async def test_one_question_at_a_time(api: httpx.AsyncClient, scene: Scene) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    answers = await asyncio.gather(
        _ask(api, scene, routine, second), _ask(api, scene, routine, scene.member)
    )
    assert sorted(each.status_code for each in answers) == [200, 409]
    [first] = [each for each in answers if each.status_code == 200]
    [late] = [each for each in answers if each.status_code == 409]
    question = first.json()["hand_over"]
    assert late.json()["routine"]["hand_over"] == question
    # The same one sent again is no second one.
    again = await _ask(
        api,
        scene,
        routine,
        second.model_copy(update={"user_id": question["asked_user_id"]}),
    )
    assert again.json()["hand_over"] == question
    assert await _steps(routine) == ["ASKED"]


async def test_who_may_ask_whom(api: httpx.AsyncClient, scene: Scene) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    takers = f"{_path(scene, routine)}/hand-over"
    listed = await api.get(takers, headers=scene.headers(scene.lead))
    assert listed.json() == {
        "people": [{"user_id": second.user_id, "is_team_admin": True}]
    }
    refusals = {
        "a member": (await _ask(api, scene, routine, scene.member)).status_code,
        "the owner, from outside": (
            await _ask(api, scene, routine, scene.owner)
        ).status_code,
        "a stranger": (await _ask(api, scene, routine, scene.stranger)).status_code,
        "oneself": (await _ask(api, scene, routine, scene.lead)).status_code,
        "by a colleague": (
            await _ask(api, scene, routine, scene.member, by=second)
        ).status_code,
        "by a member": (
            await _ask(api, scene, routine, second, by=scene.member)
        ).status_code,
        "by the owner": (
            await _ask(api, scene, routine, second, by=scene.owner)
        ).status_code,
        "by an outsider": (
            await _ask(api, scene, routine, second, by=scene.outsider)
        ).status_code,
        "as it was before": (
            await _ask(api, scene, routine, second, version="another")
        ).status_code,
    }
    assert refusals == {
        "a member": 400,
        "the owner, from outside": 400,
        "a stranger": 400,
        "oneself": 400,
        "by a colleague": 409,
        "by a member": 403,
        "by the owner": 403,
        "by an outsider": 404,
        "as it was before": 409,
    }
    for person, status in ((scene.member, 403), (scene.outsider, 404)):
        refused = await api.get(takers, headers=scene.headers(person))
        assert refused.status_code == status

    await api.post(
        f"{_path(scene, routine)}/disable", headers=scene.headers(scene.lead)
    )
    assert (await _ask(api, scene, routine, second)).status_code == 409
    assert await _steps(routine) == []

    await _every_member_manages(scene)
    listed = await api.get(takers, headers=scene.headers(scene.lead))
    assert {p["user_id"]: p["is_team_admin"] for p in listed.json()["people"]} == {
        second.user_id: True,
        scene.member.user_id: False,
    }


async def test_another_teams_expert_is_no_way_to_a_question(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The path's expert has to be the routine's, whoever calls."""
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    question = await _asked(api, scene, routine, second)
    elsewhere = scene.experts(f"/not-this-one/routines/{routine.id}/hand-over")
    for path, person in (
        (f"{elsewhere}/{question}/take-back", scene.lead),
        (f"{elsewhere}/{question}/decline", second),
    ):
        refused = await api.post(path, headers=scene.headers(person))
        assert refused.status_code == 404
    assert await _steps(routine) == ["ASKED"]


async def test_an_erased_accounts_name_goes_from_the_question(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It wants an id as a real account has one.
    monkeypatch.setattr(database, "delete_skills_cache", AsyncMock(return_value=0))
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    await _asked(api, scene, routine, second)
    subject = Subject(user_id=second.user_id, email=None, sole_org_ids=[])
    dry = await database.delete_rows(subject, dry_run=True)
    assert dry.counts["hand_overs_unnamed"] == 1
    done = await database.delete_rows(subject, dry_run=False)
    assert done.counts["hand_overs_unnamed"] == 1

    [entry] = await _entries(routine)
    assert second.user_id not in entry.model_dump_json()
    said = (await _seen(api, scene, routine, scene.lead))["hand_over"]
    assert (said["state"], said["asked_user_id"]) == ("cannot", None)


async def test_many_entries_are_one_read_through_the_index(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    routines = [await _on(api, scene, {"title": f"No. {n}"}) for n in range(3)]
    second = await _second_manager(scene)
    for routine in routines:
        question = await _asked(api, scene, routine, second)
        # An older one of each, and much that isn't about handing on.
        await db.auditlog.create_many(
            data=[
                {
                    "actorUserId": scene.lead.user_id,
                    "entityType": kind,
                    "entityId": routine.id,
                    "action": "TEAM_ROUTINE_HAND_OVER_TAKEN_BACK",
                    "afterJson": SafeJson({"handOverId": f"{question}-{n}"}),
                    "createdAt": datetime.now(UTC) - timedelta(days=1, minutes=n),
                }
                for kind in (HAND_OVER, "Expert")
                for n in range(300)
            ]
        )
    reads: list[tuple[Any, ...]] = []
    read = team_routine_hand_over.query_raw_with_schema

    async def counted(query: str, *args: Any, **options: Any) -> Any:
        reads.append((query, *args))
        return await read(query, *args, **options)

    monkeypatch.setattr(team_routine_hand_over, "query_raw_with_schema", counted)
    rows = [(routine, scene.squad) for routine in routines]
    found = await asked_to_take_over(second.user_id, scene.org_id, rows)
    assert set(found) == {routine.id for routine in routines}
    [(query, *args)] = reads
    async with transaction() as tx:
        # So few rows are quicker read whole: what counts is that the index serves it.
        await tx.execute_raw("SET LOCAL enable_seqscan = off")
        plan = await query_raw_with_schema(f"EXPLAIN {query}", *args, client=tx)
    assert "AuditLog_entityType_entityId_idx" in str(plan)


def _path(scene: Scene, routine: prisma.models.ExpertRoutine) -> str:
    return scene.experts(f"/{routine.expertId}/routines/{routine.id}")


async def _ask(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    whom: Account,
    *,
    by: Account | None = None,
    version: str | None = None,
) -> httpx.Response:
    return await api.post(
        f"{_path(scene, routine)}/hand-over",
        json={"user_id": whom.user_id, "version": version},
        headers=scene.headers(by or scene.lead),
    )


async def _asked(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    whom: Account,
) -> str:
    asked = await _ask(api, scene, routine, whom)
    assert asked.status_code == 200, asked.text
    return asked.json()["hand_over"]["id"]


async def _end(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    person: Account,
    question: str,
    way: str,
) -> httpx.Response:
    return await api.post(
        f"{_path(scene, routine)}/hand-over/{question}/{way}",
        headers=scene.headers(person),
    )


async def _agree(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    person: Account,
    question: str,
    version: str | None = None,
) -> httpx.Response:
    return await api.post(
        f"{_path(scene, routine)}/enable",
        json={"hand_over_id": question, "version": version},
        headers=scene.headers(person),
    )


async def _change(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    person: Account,
    body: dict[str, str],
) -> None:
    changed = await api.patch(
        _path(scene, routine), json=body, headers=scene.headers(person)
    )
    assert changed.status_code == 200, changed.text


async def _seen(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    person: Account,
) -> dict[str, Any]:
    listed = await api.get(
        scene.experts(f"/{routine.expertId}/routines"), headers=scene.headers(person)
    )
    assert listed.status_code == 200, listed.text
    [seen] = [each for each in listed.json()["routines"] if each["id"] == routine.id]
    return seen


async def _set(routine: prisma.models.ExpertRoutine, **data: Any) -> None:
    await db.expertroutine.update(where={"id": routine.id}, data=data)


async def _only_admins_manage(scene: Scene) -> None:
    await db.team.update(where={"id": scene.squad}, data={"expertManagers": "ADMINS"})


async def _responsible(routine: prisma.models.ExpertRoutine) -> str | None:
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    return row.responsibleUserId


async def _entries(
    routine: prisma.models.ExpertRoutine,
) -> list[prisma.models.AuditLog]:
    return await db.auditlog.find_many(
        where={"entityType": HAND_OVER, "entityId": routine.id},
        order={"createdAt": "asc"},
    )


async def _steps(routine: prisma.models.ExpertRoutine) -> list[str]:
    return [
        each.action.removeprefix("TEAM_ROUTINE_HAND_OVER_")
        for each in await _entries(routine)
    ]
