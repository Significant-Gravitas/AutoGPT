import uuid
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock, Mock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.copilot.gate import chat_rules, held
from backend.data import redis_client
from backend.util.testing import is_tcp_port_reachable

SCOPES = get_args(chat_rules.Scope)


class _Redis:
    def __init__(self, data: dict[str, str] | None = None) -> None:
        self.data = data or {}
        self.left: dict[str, int] = {}

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.data[key] = value

    async def eval(self, _script: str, _keys: int, key: str, *args: str) -> int:
        """As `string_compare_and_set` writes: only over what still reads as expected."""
        expected, new = args[0], args[1]
        if self.data.get(key) != expected:
            return 0
        if new:
            self.data[key] = new
        else:
            del self.data[key]
        return 1

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def pttl(self, key: str) -> int:
        return self.left.get(key, -1)

    async def mget_nonatomic(self, keys: list[str]) -> list[str | None]:
        return [self.data.get(key) for key in keys]


@pytest.fixture
def redis():
    store = _Redis()
    with patch.object(chat_rules, "get_redis_async", AsyncMock(return_value=store)):
        yield store


def _row(status: ReviewStatus, subject: str = "mcp:h/t") -> SimpleNamespace:
    return SimpleNamespace(status=status, payload={"subject": {"key": subject}})


async def test_an_approved_card_rules_on_the_subject_it_named(redis):
    await chat_rules.set_answer_rules(
        "s", "u", {"a": _row(ReviewStatus.APPROVED)}, {"a": "allow"}, {"a": "mcp:h/t"}
    )
    assert await _rule("s", "mcp:h/t") == "allow"
    assert await _rule("s", "mcp:h/other") is None
    assert await _rule("other-chat", "mcp:h/t") is None


@pytest.mark.parametrize(
    "status, keys",
    [
        (ReviewStatus.REJECTED, {"a": "mcp:h/t"}),
        (ReviewStatus.WAITING, {"a": "mcp:h/t"}),
        # A held read or a money card offers no key, so a click cannot rule on it.
        (ReviewStatus.APPROVED, {}),
    ],
)
async def test_only_an_approved_subject_card_sets_a_rule(redis, status, keys):
    await chat_rules.set_answer_rules(
        "s", "u", {"a": _row(status)}, {"a": "allow"}, keys, {"a": "team"}
    )
    assert redis.data == {}


@pytest.mark.parametrize("named, rule", [("mcp:h/t", "allow"), ("mcp:h/other", None)])
async def test_a_rule_lands_only_on_what_its_card_named(redis, named, rule):
    """The call held under the card's id can be another than the one it opened for."""
    card = _row(ReviewStatus.APPROVED, named)
    await chat_rules.set_answer_rules(
        "s", "u", {"a": card}, {"a": "allow"}, {"a": "mcp:h/t"}
    )
    assert await _rule("s", "mcp:h/t") == rule
    assert await _rule("s", "mcp:h/other") is None


@pytest.mark.parametrize(
    "lookup",
    [AsyncMock(side_effect=OSError), AsyncMock(return_value=None)],
    ids=["fails", "finds nothing"],
)
async def test_an_unknown_chat_is_looked_up_once_and_costs_only_the_wider_rules(
    redis, lookup
):
    thing, shell = (
        _row(ReviewStatus.APPROVED, key) for key in ("mcp:h/t", "bash_exec")
    )
    with patch.object(chat_rules, "get_chat_session_metadata", lookup):
        await chat_rules.set_answer_rules(
            "s",
            "u",
            {"a": thing, "b": shell},
            {"a": "allow", "b": "judge"},
            {"a": "mcp:h/t", "b": "bash_exec"},
            {"a": "expert", "b": "expert"},
        )
    lookup.assert_awaited_once()
    assert await _rule("s", "mcp:h/t") == "allow"
    assert await _rule("s", "bash_exec") == "judge"
    assert await _rule("other-chat", "mcp:h/t") is None


async def test_a_later_answer_replaces_the_rule(redis):
    await chat_rules.set_ask("s", "mcp:h/t", "u", None)
    await chat_rules.set_rule("s", "u", "mcp:h/t", "judge")
    assert await _rule("s", "mcp:h/t") == "judge"


@pytest.mark.parametrize(
    "found, left",
    [
        ("allow", "judge"),
        # It may be an allow.
        ("unreadable", "judge"),
        ("judge", None),
        ("ask", None),
        (None, None),
    ],
)
async def test_a_rejection_that_sets_no_ask_takes_back_an_allow(redis, found, left):
    hit = chat_rules.RuleHit(rule=found) if found else None
    with patch.object(chat_rules, "rule_for", AsyncMock(return_value=hit)):
        await chat_rules.take_back_allow("s", "bash_exec", "u", None)
    assert await _rule("s", "bash_exec") == left


async def test_a_chat_rule_counts_only_for_who_gave_it(redis):
    await chat_rules.set_rule("s", "u", "mcp:h/t", "allow")
    await chat_rules.set_ask("s", "mcp:h/other", "u", None)
    for key, theirs in (("mcp:h/t", "allow"), ("mcp:h/other", "ask")):
        assert await _rule("s", key) == theirs
        assert await chat_rules.rule_for("s", key, "somebody-else", None) is None


_CREATED = datetime(2026, 12, 1, tzinfo=UTC)
_BEFORE, _AFTER = _CREATED - timedelta(minutes=1), _CREATED + timedelta(minutes=1)
_NOW = _CREATED + timedelta(days=1)


@pytest.mark.parametrize(
    "stored, stored_at, asker, others_in_it, means",
    [
        # The chat's own, and nobody else can have given it.
        ("allow", _AFTER, "u", False, "allow"),
        ("judge", _AFTER, "u", False, "judge"),
        ("ask", _AFTER, "u", False, "ask"),
        # From before rules had decisions, when each one meant ask.
        ("1", _AFTER, "u", False, "ask"),
        # Stored under the same id before this chat was made.
        ("allow", _BEFORE, "u", False, None),
        ("ask", _BEFORE, "u", False, None),
        # Anyone in the chat may have given it.
        ("allow", _AFTER, "u", True, None),
        ("judge", _AFTER, "u", True, None),
        ("ask", _AFTER, "u", True, "unreadable"),
        ("allow", _AFTER, "guest", True, None),
        ("ask", _AFTER, "guest", True, "unreadable"),
        # Somebody else asking in a chat only its creator has been in.
        ("allow", _AFTER, "somebody-else", False, None),
        # No telling when it was stored.
        ("allow", None, "u", False, None),
        ("ask", None, "u", False, "unreadable"),
    ],
)
async def test_what_a_rule_from_before_they_named_a_person_means(
    redis, stored, stored_at, asker, others_in_it, means
):
    key = "copilot:gate:ask:s:mcp:h/t"
    redis.data[key] = stored
    if stored_at is not None:
        left = stored_at + timedelta(days=90) - _NOW
        redis.left[key] = int(left.total_seconds() * 1000)
    chat = SimpleNamespace(
        user_id="u", started_at=_CREATED, is_multiplayer=others_in_it
    )
    with (
        patch.object(chat_rules, "datetime", Mock(now=Mock(return_value=_NOW))),
        patch.object(
            chat_rules, "get_chat_session_metadata", AsyncMock(return_value=chat)
        ),
    ):
        hit = await chat_rules.rule_for("s", "mcp:h/t", asker, None)
        assert (hit.rule if hit else None) == means

        await chat_rules.set_rule("s", asker, "mcp:h/t", "judge")
        hit = await chat_rules.rule_for("s", "mcp:h/t", asker, None)
        assert hit is not None and hit.rule == "judge"


async def test_a_dropped_old_rule_leaves_the_wider_ones_to_decide(redis):
    redis.data["copilot:gate:ask:s:mcp:h/t"] = "allow"
    await _set("expert", "judge")
    with patch.object(
        chat_rules, "get_chat_session_metadata", AsyncMock(return_value=None)
    ):
        assert await _rule("s", "mcp:h/t", "frankie") == "judge"


async def test_an_unreadable_store_asks():
    with patch.object(
        chat_rules, "get_redis_async", AsyncMock(side_effect=ConnectionError)
    ):
        assert await _rule("s", "mcp:h/t") == "unreadable"


@pytest.mark.parametrize(
    "narrow, wide", [("chat", "expert"), ("chat", "team"), ("expert", "team")]
)
@pytest.mark.parametrize("narrow_rule, wide_rule", [("ask", "allow"), ("allow", "ask")])
async def test_the_narrowest_rule_decides(redis, narrow, wide, narrow_rule, wide_rule):
    await _set(wide, wide_rule)
    await _set(narrow, narrow_rule)
    assert await _rule("s", "mcp:h/t", "frankie") == narrow_rule


async def test_an_expert_rule_holds_only_in_that_experts_chats(redis):
    await _set("expert", "allow")
    assert await _rule("other-chat", "mcp:h/t", "frankie") == "allow"
    assert await _rule("other-chat", "mcp:h/t", "maria") is None
    assert await _rule("other-chat", "mcp:h/t", None) is None


async def test_a_rejection_revokes_every_wider_rule_that_would_have_run_it(redis):
    await _set("expert", "allow")
    await _set("team", "judge")
    await chat_rules.set_ask("s", "mcp:h/t", "u", "frankie")

    assert await _rule("s", "mcp:h/t", "frankie") == "ask"
    assert await _rule("other-chat", "mcp:h/t", "frankie") == "ask"
    assert await _rule("other-chat", "mcp:h/t", "maria") == "ask"


async def test_a_rejection_writes_no_wider_rule_where_there_was_none(redis):
    await chat_rules.set_ask("s", "mcp:h/t", "u", "frankie")
    assert await _rule("other-chat", "mcp:h/t", "frankie") is None


@pytest.mark.parametrize("up_to", SCOPES)
async def test_a_yes_is_taken_back_up_to_the_scope_it_is_asked_for(redis, up_to):
    """One to the supervisor's judgement becomes a no, so that nothing runs more freely
    than before. A no stays."""
    for scope, rule in (("chat", "allow"), ("expert", "judge"), ("team", "allow")):
        await _set(scope, rule)
    await chat_rules.set_rule("s", "u", "declined", "ask")
    keys = {"mcp:h/t", "declined", "never-asked"}
    assert await chat_rules.yes_reaches("s", keys, "u", "frankie") == "team"

    await chat_rules.take_back([("s", "frankie")], keys, "u", up_to=up_to)

    left = {"chat": "team", "expert": "team", "team": None}[up_to]
    assert await chat_rules.yes_reaches("s", keys, "u", "frankie") == left
    in_this_chat = {"chat": "judge", "expert": "ask", "team": "ask"}[up_to]
    assert await _rule("s", "mcp:h/t", "frankie") == in_this_chat
    another_experts = {"chat": "allow", "expert": "allow", "team": None}[up_to]
    assert await _rule("s2", "mcp:h/t", "maria") == another_experts
    assert await _rule("s", "declined", "frankie") == "ask"


async def test_a_yes_is_taken_back_in_each_chat_it_is_asked_for(redis):
    for chat in ("s", "s2", "s3"):
        await chat_rules.set_rule(chat, "u", "mcp:h/t", "allow")
    await chat_rules.set_scoped_rule("expert", "u", "maria", "mcp:h/t", "allow")

    chats = [("s", "frankie"), ("s2", "maria")]
    await chat_rules.take_back(chats, ["mcp:h/t"], "u", up_to="team")

    assert await _rule("s", "mcp:h/t", "frankie") is None
    assert await _rule("s2", "mcp:h/t", "maria") is None
    assert await _rule("s3", "mcp:h/t") == "allow"


async def test_the_widest_yes_goes_last(redis, monkeypatch):
    """What a try that failed halfway left is found by it."""
    for scope in SCOPES:
        await _set(scope, "allow")
    left = []
    delete = redis.eval

    async def watched(*args):
        done = await delete(*args)
        left.append(await chat_rules.yes_reaches("s", ["mcp:h/t"], "u", "frankie"))
        return done

    monkeypatch.setattr(redis, "eval", watched)
    await chat_rules.take_back([("s", "frankie")], ["mcp:h/t"], "u", up_to="team")

    assert left == ["team", "team", None]


async def test_a_no_given_while_a_yes_is_taken_back_stays(redis, monkeypatch):
    await _set("chat", "allow")
    read = redis.mget_nonatomic

    async def then_declined(keys):
        found = await read(keys)
        await chat_rules.set_ask("s", "mcp:h/t", "u", "frankie")
        return found

    with monkeypatch.context() as meanwhile:
        meanwhile.setattr(redis, "mget_nonatomic", then_declined)
        await chat_rules.take_back([("s", "frankie")], ["mcp:h/t"], "u", up_to="team")

    assert await _rule("s", "mcp:h/t", "frankie") == "ask"


@pytest.mark.parametrize(
    "chat, expert, team, reaches",
    [
        ("allow", None, None, "chat"),
        ("allow", "allow", None, "expert"),
        ("allow", None, "allow", "team"),
        (None, "judge", "judge", "team"),
        # The user's other chats with the Expert go by its rule, which differs.
        ("allow", "judge", "allow", "chat"),
        ("judge", "judge", "allow", "expert"),
        (None, None, None, None),
    ],
)
async def test_how_far_the_rule_a_chat_goes_by_holds(
    redis, chat, expert, team, reaches
):
    for scope, rule in (("chat", chat), ("expert", expert), ("team", team)):
        if rule is not None:
            await _set(scope, rule)

    assert await chat_rules.rule_reaches("s", "mcp:h/t", "u", "frankie") == reaches
    here = "chat" if chat else None
    only_here = await chat_rules.rule_reaches(
        "s", "mcp:h/t", "u", "frankie", this_chat_only=True
    )
    assert only_here == here


async def test_how_far_a_yes_reaches_leaves_out_what_does_not_count_here(redis):
    await _set("expert", "allow")
    assert await chat_rules.yes_reaches("s", ["mcp:h/t"], "u", "maria") is None
    assert (
        await chat_rules.yes_reaches(
            "s", ["mcp:h/t"], "u", "frankie", this_chat_only=True
        )
        is None
    )
    assert await chat_rules.yes_reaches("s", ["mcp:h/t"], "u", "frankie") == "expert"


async def test_every_level_is_read_in_one_call(redis):
    """The lookup sits on every gated call, so it must not pay a round trip per level."""
    await _set("team", "allow")
    reads = AsyncMock(side_effect=redis.mget_nonatomic)
    with (
        patch.object(redis, "mget_nonatomic", reads),
        patch.object(redis, "get", AsyncMock(side_effect=AssertionError)),
    ):
        assert await _rule("s", "mcp:h/t", "frankie") == "allow"
    reads.assert_awaited_once()


@pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="local redis cluster not reachable",
)
async def test_the_narrowest_rule_decides_on_a_real_cluster():
    """The keys hash to different slots, which only a real cluster refuses
    to read together."""
    user, chat, key = (f"u-{uuid.uuid4()}", f"s-{uuid.uuid4()}", "mcp:h/t")
    keys = [
        chat_rules._key(chat, user, key),
        chat_rules._scoped_key("expert", user, "frankie", key),
        chat_rules._scoped_key("team", user, None, key),
    ]
    try:
        await chat_rules.set_scoped_rule("team", user, None, key, "judge")
        hit = await chat_rules.rule_for(chat, key, user, "frankie")
        assert hit is not None and (hit.rule, hit.scope) == ("judge", "team")

        await chat_rules.set_scoped_rule("expert", user, "frankie", key, "allow")
        hit = await chat_rules.rule_for(chat, key, user, "frankie")
        assert hit is not None and (hit.rule, hit.scope) == ("allow", "expert")

        await chat_rules.set_rule(chat, user, key, "ask")
        hit = await chat_rules.rule_for(chat, key, user, "frankie")
        assert hit is not None and (hit.rule, hit.scope) == ("ask", "chat")

        await chat_rules.take_back([(chat, "frankie")], [key], user, up_to="team")
        assert await chat_rules.yes_reaches(chat, [key], user, "frankie") is None
        hit = await chat_rules.rule_for(chat, key, user, "frankie")
        assert hit is not None and hit.rule == "ask"
    finally:
        redis = await redis_client.get_redis_async()
        for k in keys:
            await redis.delete(k)


@pytest.mark.parametrize(
    "scope, otto, reason",
    [
        ("chat", False, chat_rules.DECLINED),
        ("expert", False, "You declined this in every chat with this Expert on 5 Sep."),
        ("expert", True, "You declined this in every chat with Otto on 5 Sep."),
        ("team", False, "You declined this for every Expert on your team on 5 Sep."),
    ],
)
def test_a_decline_names_its_scope_and_day(scope, otto, reason):
    since = None if scope == "chat" else date(2026, 9, 5)
    hit = chat_rules.RuleHit(rule="ask", scope=scope, since=since, otto=otto)
    assert hit.reason == reason


async def test_a_held_call_offers_the_key_its_card_can_rule_on():
    calls = {
        "mcp": held.HeldCall(
            review_id="mcp",
            tool_name="run_capability",
            tool_call_id="c",
            args={},
            rule_key="mcp:h/t",
        ),
        "tool": held.HeldCall(
            review_id="tool",
            tool_name="bash_exec",
            tool_call_id="c",
            args={},
            rule_key="bash_exec",
        ),
        "read": held.HeldCall(
            review_id="read", tool_name="web_fetch", tool_call_id="c", args={}
        ),
        # Parked over the spend ceiling: reads never consult a rule.
        "paid": held.HeldCall(
            review_id="paid",
            tool_name="consult_teammate",
            tool_call_id="c",
            args={},
            rule_key="consult_teammate",
        ),
    }
    with patch.object(held, "_held", AsyncMock(return_value=calls)):
        keys = await held.subject_keys("s", ["mcp", "tool", "read", "paid", "gone"])
    assert keys == {"mcp": "mcp:h/t", "tool": "bash_exec"}


async def test_an_unreadable_store_approves_without_a_rule():
    with patch.object(held, "_held", AsyncMock(side_effect=ConnectionError)):
        assert await held.subject_keys("s", ["mcp"]) == {}


async def _set(scope: str, rule: chat_rules.ChatRule) -> None:
    if scope == "chat":
        await chat_rules.set_rule("s", "u", "mcp:h/t", rule)
    else:
        await chat_rules.set_scoped_rule(scope, "u", "frankie", "mcp:h/t", rule)


async def _rule(session_id: str, key: str, expert_id: str | None = None):
    hit = await chat_rules.rule_for(session_id, key, "u", expert_id)
    return hit.rule if hit else None
