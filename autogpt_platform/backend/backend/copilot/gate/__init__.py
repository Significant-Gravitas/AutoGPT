"""AutoPilot approval modes — one gate in front of every tool call.

Ordering is the design, cheapest and most certain first:

1. gate inactive                          -> ALLOW (today's behaviour); in
   shadow the steps below are judged after the call is let through, and
   recorded instead of enforced (``action_shadow.py``)
2. an approval for exactly these args     -> ALLOW, consumed single-use;
   a proposal card's Approve of the id a confirm applies counts as one
3. what the call acts on: a block, workflow or MCP tool's own effect, or
   the tool's; a call that runs nothing never asks
4. the user's rule on that subject in this chat -> allow, judge or ask; a
   shell command they rejected here, or another way to do the same, asks
   whatever the rule and the mode say (``repeat``)
5. otherwise the mode's verdict for that effect: run, ask, or the supervisor. An
   outward call, which Auto asks about, goes to the tuned judge for the people whom it
   decides for (``deciding.outward_judgement``)

The supervisor is last because it is the least trusted step: it can only turn
a run into a question, never the reverse. ``deciding`` picks which judge that is.
The tuned one can also send the call back to the assistant with no question.
"""

import asyncio
import logging
import time
import uuid
from functools import partial
from typing import Any, Awaitable, Callable, Literal, TypeVar

from prisma.enums import ReviewStatus
from pydantic import BaseModel, ConfigDict

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.context import (
    get_current_envelope,
    get_current_sandbox,
    is_local_pc_executor,
)
from backend.copilot.model import ChatSession, chat_of_origin
from backend.copilot.stopped_call import Stopped
from backend.copilot.tree import raise_ceiling, spent_past_ceiling
from backend.copilot.trial_cost_context import capture_cost_context
from backend.platform_linking.models import Platform
from backend.util.feature_flag import Flag, get_flag_variant, read_as_boolean

from . import (
    action_shadow,
    chat_rules,
    code_summary,
    deciding,
    decision_events,
    declined,
    held,
    outward_count,
    repeat,
)
from . import review as review_store
from . import shadow_arms
from .card_approval import approved_on_card
from .check_words import refusal_message
from .classifier import Judgement, supervise
from .executed_files import RunFiles
from .file_finder import shortened
from .headline import Headline
from .judged_input import RUN_FILES_KEY, RUNS_KEY, judged_args, typed_messages
from .policy import (
    DEFAULT_MODE,
    LINKED_CHAT_PLATFORMS,
    PARKABLE,
    AutopilotMode,
    Effect,
    Verdict,
    effect_for,
    estimate_for,
    is_shell,
    is_stricter,
    strictest_mode,
    verdict_for_effect,
)
from .spent_approval import FoldPass, passing, take_pass, unmatched, use
from .subject import Subject
from .their_day import day_for
from .tuned_answer import TunedAnswer

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

_ALREADY_HELD = "This exact call is already waiting for the user's approval."
_NOT_ENFORCED = (
    "This expert acts only while approvals are on for the user, and right now they "
    "are off or could not be checked. Tell the user and stop."
)
_CONSUMED = (
    "This approval was already used by an identical call that ran. "
    "Do not retry; tell the user what ran."
)
_REJECTED = (
    "The user declined this action. Do not retry it, do not adjust the "
    "arguments and try again, and do not use a different tool to achieve the "
    "same effect. Tell them it was not done and ask what they want instead."
)
_UNRECORDABLE = (
    "This action needs the user's approval, but the approval request could "
    "not be recorded, so nothing ran. Tell the user and stop."
)
_ASK_FIRST = "Ask First is on for this chat, so this action needs your approval."
_OUTWARD = "This action reaches outside the platform, so it needs your approval."
_TOO_MANY_SCRIPTS = (
    "This command could run too many files for the automatic check to read. "
    "Approve it yourself, or ask for it in smaller pieces."
)
# The longest a card waits for what it says in plain words: for both models, and for the
# files that the call runs where no judge has had them read.
_PLAIN_WORDS_S = 12.0
_FILES_UNREAD = "What the code runs could not be read."
# Any other linked platform has no buttons to answer a card with, so it runs
# ungated: a held call would strand the chat.
CARDLESS_PLATFORMS = (
    frozenset(p.value.lower() for p in Platform) - LINKED_CHAT_PLATFORMS
)
# One approval of a paid read over the ceiling buys one more dollar.
CEILING_UNIT_MICRODOLLARS = 1_000_000
# Paid steps that otherwise run in every mode; the costliest blocks are workspace.
METERED = frozenset({Effect.READ, Effect.WORKSPACE})
# The user's own word on the subject in this chat outranks the mode's rule.
_RULE_VERDICTS = {
    "allow": Verdict.RUN,
    "judge": Verdict.JUDGE,
    "ask": Verdict.ASK,
    "unreadable": Verdict.ASK,
}


class Decision(BaseModel):
    """``allowed`` is the only field the caller may act on."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: str = ""
    review_id: str | None = None
    # The held card's headline, ids resolved, for the chat's own row.
    headline: Headline | None = None
    # The user approved this exact call on a card, so nothing downstream asks again.
    approved: bool = False
    # What that card said the call acts on, which may have changed since.
    approved_subject: str | None = None
    # An active gate reached a verdict on this call: a card, a rule, the mode
    # or the supervisor. Nothing downstream asks again.
    decided: bool = False
    # The tuned judge sent it back with no card, and why.
    stopped: Stopped | None = None


class Ruling(BaseModel):
    """The user's rule, the mode or the supervisor on one subject."""

    model_config = ConfigDict(frozen=True)

    run: bool
    # Why it asks, or what let it run: the audit line on an approved step.
    reason: str = ""
    reason_kind: review_store.ReasonKind = "mode"
    by: Literal["rule", "mode", "supervisor"] = "mode"
    # Set where the command does again what the user rejected, or may.
    repeat: declined.Repeat | None = None
    # The judge's answer, where one decided.
    judgement: Judgement | None = None
    spend: dict[str, int] | None = None

    @property
    def tuned(self) -> TunedAnswer | None:
        return self.judgement.tuned if self.judgement else None


ALLOW = Decision(allowed=True)
DECIDED = Decision(allowed=True, decided=True)

GateMode = Literal["enforce", "shadow", "off"]
SHADOW_VARIANT = "shadow"


async def gate_active(user_id: str | None, session: ChatSession) -> bool:
    return await gate_mode(user_id, session) == "enforce"


async def gate_mode(user_id: str | None, session: ChatSession) -> GateMode:
    """``copilot-auto-mode`` enforces when true or "enforce"; its "shadow"
    variant judges and records every call, holding nothing. Every tool call
    asks, so the flag is read once, as its boolean readers read it."""
    if not user_id or not await answered_from_chat_of_origin(user_id, session):
        return "off"
    served = await get_flag_variant(Flag.COPILOT_AUTO_MODE, user_id)
    if read_as_boolean(Flag.COPILOT_AUTO_MODE, served):
        return "enforce"
    return "shadow" if served == SHADOW_VARIANT else "off"


async def answered_from_chat_of_origin(
    user_id: str | None, session: ChatSession
) -> bool:
    """Whether a signed-in user can answer a card for this session's work.

    A sub-session runs work delegated from another chat and answers to the
    gate of the chat the work started in. A sub whose chat is gone stays gated.
    """
    if not user_id:
        return False
    origin = await chat_of_origin(session.metadata)
    if origin is None:
        return True
    # Sessions nobody is watching stay unchecked until they get their own path.
    return (
        origin.origin == "interactive"
        and origin.source_platform not in CARDLESS_PLATFORMS
    )


def resolve_mode(session: ChatSession) -> AutopilotMode:
    if session.metadata.source_platform in LINKED_CHAT_PLATFORMS:
        return "auto"
    return session.metadata.autopilot_mode or DEFAULT_MODE


async def active_mode(
    user_id: str | None, session: ChatSession
) -> AutopilotMode | None:
    """The mode the gate enforces on this turn, or None when it is inert."""
    return resolve_mode(session) if await gate_active(user_id, session) else None


def child_autopilot_mode(
    parent: ChatSession, expert_default: AutopilotMode | None
) -> AutopilotMode:
    """The mode a delegated or handed-off thread starts on: what the parent's
    gate enforces, not what the parent stored, tightened by the expert's own
    default where that is stricter."""
    mode = resolve_mode(parent)
    return mode if expert_default is None else strictest_mode(mode, expert_default)


async def check_action(
    tool_name: str,
    args: dict[str, Any],
    user_id: str | None,
    session: ChatSession,
    tool_call_id: str = "",
    subject_of: Callable[[], Awaitable[Subject | None]] | None = None,
    context_of: Callable[[], Awaitable[RunFiles | None]] | None = None,
    args_bound: bool = False,
) -> Decision:
    """``subject_of`` resolves what the call acts on; it runs only once no
    approval answers the call, so an approved call is never re-derived.
    ``context_of`` reads the files the call runs, for the judges only.
    ``args_bound``: the tool already resolved ``args``, which a held call keeps
    so its replay does not resolve them again.

    Shadow walks these same steps in ``_shadow_inputs`` and ``_shadow_finding``
    without spending anything; a step added or moved here must be mirrored
    there. Which judge decides is not: the gate's own does there, and the rule for
    outward calls, with the tuned judge beside them (``shadow_arms``)."""
    if user_id and passing():
        fold_pass = take_pass(
            review_store.review_id_for(session.session_id, user_id, tool_name, args)
        )
        if fold_pass is not None:
            return await _on_fold_pass(fold_pass, user_id, session)
        unmatched()
    gating = await gate_mode(user_id, session)
    if gating != "enforce" and session.metadata.team_expert:
        # How much a team's expert may do without asking is its managers' to say.
        # Its turn started with approvals enforced (`team_expert_chats_enabled`);
        # switched off since, or not read just now, they ask nobody.
        if _never_gated(tool_name):
            return ALLOW
        return Decision(allowed=False, reason=_NOT_ENFORCED)
    if gating == "off":
        return ALLOW
    assert user_id is not None
    if gating == "shadow":
        # The MCP seam passes no id. A stand-in, like the one the SDK engine
        # gives its tools, joins each judge's event to this call's alone.
        tool_call_id = tool_call_id or f"sdk-{uuid.uuid4().hex[:12]}"
        await action_shadow.judge_later(
            user_id,
            session,
            mode=resolve_mode(session),
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            inputs=partial(
                _shadow_inputs,
                tool_name,
                args,
                user_id,
                session,
                subject_of,
                context_of,
                tool_call_id,
            ),
            judge=partial(_shadow_finding, tool_name, args, user_id, session),
            also=partial(shadow_arms.launch, user_id),
        )
        return ALLOW

    # Reads, workspace work and the ungated tools run in every mode and can
    # never have been parked, so they skip the review and rule lookups; a paid
    # step can be parked over the ceiling, so it cannot.
    if _never_gated(tool_name):
        return ALLOW

    started = time.monotonic()
    session_id = session.session_id
    review_id = review_store.review_id_for(session_id, user_id, tool_name, args)

    review = await review_store.find_review(review_id, user_id, session_id)
    if review is not None and review.status == ReviewStatus.APPROVED:
        # Raises when the spend fails; the tool then refuses, so nothing runs.
        if await review_store.consume(review, user_id):
            return await _approved(review, user_id, session)
        # Lost the race for the card: an identical call spent it. Rarely the
        # card lapsed and another reader discarded it between this read and
        # the spend, so nothing ran on it; this call must not run either way.
        return Decision(allowed=False, reason=_CONSUMED)
    if review is not None and review.status == ReviewStatus.REJECTED:
        await review_store.discard(review, user_id)
        on_the_card = review_store.subject_key(review) or tool_name
        key = await held.rule_key(session_id, review_id, on_the_card)
        await declined.decline(session, user_id, key, args, review)
        return Decision(allowed=False, reason=_REJECTED)
    if review is not None and review.status == ReviewStatus.WAITING:
        # The first call's card and stored call stand; re-storing would
        # re-point the late result at the retry's tool call id.
        return Decision(
            allowed=False,
            reason=_ALREADY_HELD,
            review_id=review_id,
            headline=review_store.card_headline(review),
        )
    if await approved_on_card(tool_name, args, user_id, session_id):
        return Decision(allowed=True, approved=True, decided=True)

    subject = await subject_of() if subject_of is not None else None
    effect = subject.effect if subject is not None else effect_for(tool_name)
    if effect is Effect.UNGATED:
        return ALLOW
    rule_key = subject.key if subject is not None else tool_name
    estimate = subject.estimate if subject is not None else estimate_for(tool_name)
    unsupervised = resolve_mode(session) == "unsupervised"

    async def over_ceiling() -> Ruling | None:
        if effect not in METERED or estimate <= 0 or unsupervised:
            return None
        spend = await spent_past_ceiling(user_id, session.organization_id)
        if spend is None:
            return None
        return Ruling(
            run=False,
            reason=(
                f"costs about {_dollars(estimate)}, and this chat has spent "
                f"{_dollars(spend[0])} of its {_dollars(spend[1])} ceiling; "
                f"approving adds {_dollars(CEILING_UNIT_MICRODOLLARS)} to it"
            ),
            reason_kind="spend",
            spend=_spend_shown(estimate, *spend),
        )

    files_of = _once(context_of) if context_of is not None else None
    own = partial(
        _supervisor_judgement, tool_name, args, session, subject, effect, files_of
    )

    tuned = partial(
        deciding.tuned_judgement,
        user_id,
        tool_name,
        args,
        session,
        subject,
        effect,
        files_of,
        tool_call_id,
        review_id,
    )
    judge = partial(deciding.judgement, user_id, session, own, tuned)
    ruling = await rule_on(
        session,
        user_id,
        rule_key,
        effect,
        subject,
        judge,
        over_ceiling,
        repeat_of=_repeat_check(session, user_id, tool_name, rule_key, args, files_of),
        judge_outward=partial(
            deciding.outward_judgement, user_id, session, subject, effect, tuned
        ),
    )
    record = partial(
        decision_events.record_decision,
        user_id,
        session,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        mode=resolve_mode(session),
        effect=effect,
        subject=subject,
        ruled=_ruled(ruling),
        judgement=ruling.judgement,
        started=started,
    )
    if ruling.run:
        record("run")
        return DECIDED
    if ruling.tuned is not None and ruling.tuned.stopped is not None:
        record("refuse")
        return Decision(
            allowed=False,
            reason=ruling.reason,
            stopped=ruling.tuned.stopped,
            headline=review_store.headline_of(tool_name, args, subject),
        )
    call = held.HeldCall(
        review_id=review_id,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        args=args,
        args_bound=args_bound,
        rule_key=rule_key,
        envelope=get_current_envelope(),
        cost_context=await capture_cost_context(user_id),
        generation=held.card_generation(),
    )
    summary = await _in_plain_words(
        tool_name, args, subject, files_of, user_id, session
    )
    decision = await _park(call, user_id, session, subject, ruling, summary)
    record("card" if decision.review_id else "error", summary=summary)
    return decision


async def _approved(
    card: PendingHumanReviewModel, user_id: str, session: ChatSession
) -> Decision:
    """The call runs on this card, now spent. What spending it also grants is given
    here, whatever then becomes of the call."""
    if review_store.is_spend_card(card):
        await raise_ceiling(CEILING_UNIT_MICRODOLLARS)
    await outward_count.start_again(session.session_id, review_store.reason_code(card))
    await declined.approve(session.session_id, user_id, card)
    return Decision(
        allowed=True,
        approved=True,
        decided=True,
        approved_subject=review_store.subject_key(card),
    )


async def _on_fold_pass(
    fold_pass: FoldPass, user_id: str, session: ChatSession
) -> Decision:
    """A held call the fold is running reached its gate: spend the card the
    fold read here, just before the call runs, with the gate on or off, so a
    call refused before its gate never spends it. Whether the gate is on is
    read first: a read that fails must not leave the approval spent."""
    active = await gate_active(user_id, session)
    if refusal := await use(fold_pass, user_id):
        return Decision(allowed=False, reason=refusal)
    if not active:
        return ALLOW
    return await _approved(fold_pass.card, user_id, session)


async def rule_on(
    session: ChatSession,
    user_id: str,
    rule_key: str,
    effect: Effect,
    subject: Subject | None,
    judge: Callable[[], Awaitable[Judgement]],
    over_ceiling: Callable[[], Awaitable[Ruling | None]] | None = None,
    *,
    mode: AutopilotMode | None = None,
    read_rule: Callable[[], Awaitable[chat_rules.RuleHit | None]] | None = None,
    repeat_of: Callable[[], Awaitable[declined.Repeat | None]] | None = None,
    judge_outward: Callable[[], Awaitable[Judgement | None]] | None = None,
) -> Ruling:
    """The user's rule on the subject in this chat, else the mode's verdict for
    its effect, the supervisor deciding where either says judge. ``mode``
    stands in for the chat's own. ``read_rule`` reads the rule in place of the store, so
    several rulings can share one reading. ``repeat_of`` finds the command the user
    rejected that this one does again, which asks before any of that. ``judge_outward`` has
    the tuned judge's answer to what Auto itself would ask about, where it decides that.

    In a chat with a team's expert, whoever manages the team's experts set the
    mode, so a rule counts there only where it is stricter."""
    mode = mode or resolve_mode(session)
    # Only a subject that can be parked can carry a rule, so reads and
    # workspace work skip the Redis round trip.
    if effect not in PARKABLE:
        hit = None
    elif read_rule is not None:
        hit = await read_rule()
    else:
        hit = await _rule_for(session, rule_key, user_id)
    rule = hit.rule if hit else None
    if rule == "ask" and is_shell(rule_key):
        # Only a rejection from before it was kept by its command, which held them all.
        # A rule lasts 90 days, so this can go from April 2027.
        rule = "judge"
    if hit and rule in ("ask", "unreadable"):
        return Ruling(run=False, reason=hit.reason, reason_kind="rule", by="rule")
    if repeat_of is not None and (again := await repeat_of()):
        return Ruling(
            run=False,
            reason=again.reason,
            reason_kind="rule",
            by="rule",
            repeat=again,
        )
    if over_ceiling is not None and (held_for_spend := await over_ceiling()):
        return held_for_spend
    # Nobody checks what runs on a schedule, so a judge rule doesn't cover making one: the
    # mode decides, and in Auto the tuned judge where it goes outside the platform.
    if rule == "judge" and subject is not None and subject.schedules:
        rule = None
    # A judge rule covers irreversible subjects too: the user chose the supervisor.
    by_mode = verdict_for_effect(mode, effect)
    if session.metadata.team_expert and rule:
        if not is_stricter(_RULE_VERDICTS[rule], than=by_mode):
            rule = None
    verdict = _RULE_VERDICTS[rule] if rule else by_mode
    by = "rule" if rule else "mode"
    if verdict is Verdict.RUN:
        return Ruling(run=True, by=by)
    judgement = None
    if verdict is Verdict.JUDGE:
        judgement = await judge()
    elif mode == "auto" and judge_outward is not None:
        judgement = await judge_outward()
    if judgement is None and subject is not None and subject.reason:
        return Ruling(run=False, reason=subject.reason, reason_kind="subject", by=by)
    if judgement is None:
        reason = _ASK_FIRST if mode == "ask_first" else _OUTWARD
        return Ruling(run=False, reason=reason, by=by)
    # Only an ask carries the supervisor's words onto a card.
    if judgement.allowed:
        return Ruling(run=True, by="supervisor", judgement=judgement)
    return Ruling(
        run=False,
        reason=judgement.reason,
        reason_kind="subject" if judgement.tuned else "supervisor",
        by="supervisor",
        judgement=judgement,
    )


async def _rule_for(
    session: ChatSession, rule_key: str, user_id: str
) -> chat_rules.RuleHit | None:
    return await chat_rules.rule_for(
        session.session_id,
        rule_key,
        user_id,
        session.expert_id,
        this_chat_only=session.metadata.team_expert,
    )


async def _supervisor_judgement(
    tool_name: str,
    args: dict[str, Any],
    session: ChatSession,
    subject: Subject | None,
    effect: Effect,
    context_of: Callable[[], Awaitable[RunFiles | None]] | None,
    user_messages: list[str] | None = None,
) -> Judgement:
    """``user_messages``: what the user had typed when the call was made, in
    place of the chat as it stands now."""
    read = await context_of() if context_of is not None else None
    files = read or RunFiles()
    if files.unclear:
        unclear = "; ".join(shortened(files.unclear))
        return Judgement(
            allowed=False,
            reason=f"Could not tell what this runs ({unclear}), so this could not be "
            "checked.",
            code="script_unclear",
        )
    if files.too_many:
        return Judgement(allowed=False, reason=_TOO_MANY_SCRIPTS, code="too_long")
    if unread := files.unreadable:
        return Judgement(
            allowed=False,
            reason=f"Could not read {', '.join(shortened(unread))}, so this could not "
            "be checked.",
            code="files_unreadable",
        )
    outward_judged = effect is Effect.EXTERNAL_JUDGED
    # A workflow's name is its author's free text; only a block's is vouched for.
    runs = (
        subject.name
        if outward_judged and subject is not None and subject.key.startswith("block:")
        else None
    )
    return await supervise(
        tool_name=tool_name,
        args=judged_args(args, files, runs),
        user_messages=(
            user_messages if user_messages is not None else typed_messages(session)
        ),
        outward_judged=outward_judged,
    )


def _repeat_check(
    session: ChatSession,
    user_id: str,
    tool_name: str,
    rule_key: str,
    args: dict[str, Any],
    context_of: Callable[[], Awaitable[RunFiles | None]] | None,
) -> Callable[[], Awaitable[declined.Repeat | None]] | None:
    """Compares a shell command with the ones the user rejected in this chat, by the text
    of the files it runs too. None for any other call: a rule stands for its rejection.
    """
    command = args.get("command")
    if not is_shell(rule_key) or not isinstance(command, str):
        return None

    async def read() -> tuple[dict[str, Any], RunFiles]:
        files = await context_of() if context_of is not None else None
        return judged_args(args, files), files or RunFiles()

    return partial(
        repeat.of_declined, session.session_id, user_id, tool_name, command, read
    )


def _once(read: Callable[[], Awaitable[_T]]) -> Callable[[], Awaitable[_T]]:
    """``read``, for several who want what it reads: only the first one reads it."""
    answers: list[_T] = []

    async def first_or_same() -> _T:
        if not answers:
            answers.append(await read())
        return answers[0]

    return first_or_same


def _never_gated(tool_name: str) -> bool:
    """Reads, workspace work and the ungated tools run in every mode, and only
    a paid one can be parked over the spend ceiling. The enforcing gate and
    shadow both ask this one question, so they can't disagree on it."""
    return effect_for(tool_name) not in PARKABLE and not estimate_for(tool_name)


async def _shadow_inputs(
    tool_name: str,
    args: dict[str, Any],
    user_id: str,
    session: ChatSession,
    subject_of: Callable[[], Awaitable[Subject | None]] | None,
    context_of: Callable[[], Awaitable[RunFiles | None]] | None,
    tool_call_id: str = "",
) -> action_shadow.Inputs:
    """What shadow judges a call on that the call's own run could change, read
    before it runs as the enforcing gate reads it: what the user had typed, a
    proposal card's approval, what the call acts on and the files it runs, and
    for the judges beside it the chat so far (``shadow_arms``). Nothing is read
    for a call no mode gates, and nothing past the approval for an approved
    one. The approval is only looked at, never spent."""
    if _never_gated(tool_name):
        return action_shadow.Inputs(user_messages=[])
    effect = effect_for(tool_name)
    # Taken before any await, so neither a later message nor a rolled-back
    # turn can change what the judge reads.
    user_messages = typed_messages(session)
    chat = shadow_arms.snapshot(session, tool_name, tool_call_id)
    if await approved_on_card(
        tool_name, args, user_id, session.session_id, spend=False
    ):
        return action_shadow.Inputs(user_messages=user_messages, approved=True)
    subject = await subject_of() if subject_of is not None else None
    effect = subject.effect if subject is not None else effect
    files = None
    if context_of is not None and effect is not Effect.UNGATED:
        files = await context_of()
    today = await day_for(user_id, subject) if chat is not None else ""
    arm_call, arms_failed = shadow_arms.arm_call(
        chat,
        tool_name=tool_name,
        args_of=partial(judged_args, args, files),
        user_messages=user_messages,
        subject=subject,
        effect=effect,
        files=files,
        today=today,
    )
    return action_shadow.Inputs(
        user_messages=user_messages,
        subject=subject,
        files=files,
        arm_call=arm_call,
        arms_failed=arms_failed,
    )


async def _shadow_finding(
    tool_name: str,
    args: dict[str, Any],
    user_id: str,
    session: ChatSession,
    inputs: action_shadow.Inputs,
) -> action_shadow.Finding:
    """What the enforcing gate would decide about this call in each mode, on
    ``inputs`` as they were before it ran, with nothing spent: a card approval
    is only looked at, no review is read, as shadow never opens one, and the
    spend ceiling is not read, which would open the chat's ledger."""
    effect = effect_for(tool_name)
    if _never_gated(tool_name):
        return action_shadow.unjudged(effect, None)
    if inputs.approved:
        return action_shadow.unjudged(effect, None, approved=True)
    subject = inputs.subject
    effect = subject.effect if subject is not None else effect
    if effect is Effect.UNGATED:
        return action_shadow.unjudged(effect, subject)
    judged: list[Judgement] = []

    async def files_before_the_run() -> RunFiles | None:
        return inputs.files

    async def judge_once() -> Judgement:
        # Every mode that judges reads the same answer, so it is asked once.
        if not judged:
            judged.append(
                await _supervisor_judgement(
                    tool_name,
                    args,
                    session,
                    subject,
                    effect,
                    files_before_the_run,
                    user_messages=inputs.user_messages,
                )
            )
        return judged[0]

    rule_key = subject.key if subject is not None else tool_name
    rule_read: list[chat_rules.RuleHit | None] = []

    async def rule_once() -> chat_rules.RuleHit | None:
        # Every mode is ruled on one reading of the user's rule.
        if not rule_read:
            rule_read.append(await _rule_for(session, rule_key, user_id))
        return rule_read[0]

    check = _repeat_check(
        session, user_id, tool_name, rule_key, args, files_before_the_run
    )
    repeat_once = _once(check) if check is not None else None
    rulings: dict[AutopilotMode, Ruling] = {
        mode: await rule_on(
            session,
            user_id,
            rule_key,
            effect,
            subject,
            judge_once,
            mode=mode,
            read_rule=rule_once,
            repeat_of=repeat_once,
        )
        for mode in action_shadow.MODES
    }
    judgement = judged[0] if judged else None
    verdicts: dict[AutopilotMode, action_shadow.ModeVerdict] = {
        mode: _ruled(ruling) for mode, ruling in rulings.items()
    }
    return action_shadow.finding(effect, subject, verdicts, judgement)


def _ruled(ruling: Ruling) -> action_shadow.ModeVerdict:
    """A ruling in the words of the events."""
    return action_shadow.mode_verdict(
        run=ruling.run,
        by=ruling.by,
        reason_kind=ruling.reason_kind,
        judgement=ruling.judgement,
        code=ruling.repeat.code if ruling.repeat else None,
    )


async def _in_plain_words(
    tool_name: str,
    args: dict[str, Any],
    subject: Subject | None,
    files_of: Callable[[], Awaitable[RunFiles | None]] | None,
    user_id: str,
    session: ChatSession,
) -> code_summary.Summary | None:
    """What the code that the call runs does, for its card. No fault here keeps the card
    from opening, and nothing holds it up for long."""
    if subject is None and not _is_a_cloud_command(tool_name):
        return None
    try:
        async with asyncio.timeout(_PLAIN_WORDS_S):
            files = await _files_or_that_they_are_unread(files_of)
            return await code_summary.summarized(args, subject, files, user_id, session)
    except TimeoutError:
        waited = round(_PLAIN_WORDS_S * 1000)
        return code_summary.Summary(missing="timeout", ms=waited)
    except Exception:
        logger.warning(f"No plain words for a card of {tool_name}", exc_info=True)
        return code_summary.Summary(missing="failed")


def _is_a_cloud_command(tool_name: str) -> bool:
    """Not one on the person's own computer (Local PC): the models are told that the files
    are copies, and there they are the person's own."""
    return is_shell(tool_name) and not is_local_pc_executor(get_current_sandbox())


async def _files_or_that_they_are_unread(
    files_of: Callable[[], Awaitable[RunFiles | None]] | None,
) -> RunFiles | None:
    if files_of is None:
        return None
    try:
        return await files_of()
    except Exception:
        return RunFiles(unclear=[_FILES_UNREAD])


async def _park(
    call: held.HeldCall,
    user_id: str,
    session: ChatSession,
    subject: Subject | None,
    ruling: Ruling,
    summary: code_summary.Summary | None = None,
) -> Decision:
    """Cards queue per chat: the call is kept so its answer can finish it,
    under the generation stamped on the card it opens. If an identical call's
    card was already open under the id, that card's own held call answers it."""
    if not await held.remember(session.session_id, call):
        return Decision(allowed=False, reason=_UNRECORDABLE)
    headline = await review_store.open_review(
        call.review_id,
        user_id,
        session,
        call.tool_name,
        call.args,
        ruling.reason,
        subject,
        spend=ruling.spend,
        reason_kind=ruling.reason_kind,
        tool_call_id=call.tool_call_id,
        judgement=ruling.judgement,
        generation=call.generation,
        repeat=(ruling.repeat.model_dump(mode="json") if ruling.repeat else None),
        summary=summary,
    )
    if headline is None:
        await held.forget(session.session_id, call)
        return Decision(allowed=False, reason=_UNRECORDABLE)
    if not await held.kept_for_its_card(user_id, session.session_id, call):
        # That card may be about something else than this call was.
        card = await review_store.find_review(
            call.review_id, user_id, session.session_id
        )
        return Decision(
            allowed=False,
            reason=_ALREADY_HELD,
            review_id=call.review_id,
            headline=review_store.card_headline(card) if card else None,
        )
    return Decision(
        allowed=False,
        reason=ruling.reason,
        review_id=call.review_id,
        headline=headline,
    )


def _spend_shown(estimate: int, spent: int, ceiling: int) -> dict[str, int]:
    """In microdollars: the card formats money itself."""
    return {
        "estimate": estimate,
        "spent": spent,
        "ceiling": ceiling,
        "unit": CEILING_UNIT_MICRODOLLARS,
    }


def _dollars(microdollars: int) -> str:
    return f"${max(microdollars, 0) / 1_000_000:,.2f}"


__all__ = [
    "RUNS_KEY",
    "RUN_FILES_KEY",
    "Decision",
    "Ruling",
    "LINKED_CHAT_PLATFORMS",
    "active_mode",
    "check_action",
    "child_autopilot_mode",
    "gate_active",
    "gate_mode",
    "refusal_message",
    "resolve_mode",
    "rule_on",
]
