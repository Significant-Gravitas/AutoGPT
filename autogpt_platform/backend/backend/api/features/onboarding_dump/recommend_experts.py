"""The team Otto proposes off the back of the brain dump.

Runs as its own background job beside the greeting and the provider
recommendations — same contract as ``recommend.py``: never raises, never
touches the dump status, and always ends with a storable answer.

Two things make this stricter than the provider job. The roster is
content that lags demand (there is no Support or Research template
today), so a need nobody covers has to degrade into a "raise your own"
suggestion rather than a bad hire. And a hire card names a person: the
model only ever picks template ids, and the name, role and avatar on the
card are copied from the template here, so a hallucinated id can never
become a colleague the user is invited to hire.
"""

import logging
import os
from collections.abc import Sequence

from backend.api.features.experts.copy_policy import EXPERT_COPY_POLICY
from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import plan, role_skills
from backend.api.features.onboarding_dump.models import (
    ExpertRecommendations,
    RaiseSuggestion,
    RecommendedExpert,
)
from backend.api.features.onboarding_dump.plan_context import (
    PlanContext,
    prompt_block,
)
from backend.api.features.onboarding_dump.structured import request_json
from backend.util.clients import get_openai_client, helper_model

logger = logging.getLogger(__name__)

# Same reasoning as the provider job: matching needs against a roster is
# a matching task, and the onboarding loading screen waits on it.
_DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
_MODEL = os.environ.get("BRAIN_DUMP_RECOMMEND_MODEL", _DEFAULT_MODEL)
_TIMEOUT_SECONDS = 30

# The plan offers Jev this many owners to choose from and keeps three, so a
# longer answer is only a longer wait on the plan step.
MAX_EXPERTS = plan.MAX_OWNER_CANDIDATES
# The hire step lays a team out three across; the fallback has read nothing,
# so it proposes one row rather than the roster.
MAX_FALLBACK_EXPERTS = 3
MAX_REASON_CHARS = 140
MAX_DIAGNOSIS_CHARS = 240
MAX_WORKFLOW_NAMES = 3

# The ``/raise`` wizard's role ids. A suggestion is a prefilled link into
# that wizard, so anything outside this set would land on a blank draft.
RAISE_ROLES = frozenset(
    {
        "marketer",
        "sales",
        "developer",
        "researcher",
        "writer",
        "analyst",
        "recruiter",
        "support",
        "operations",
    }
)

# Said without having read anything: the fallback runs when there is no
# transcript, or when the model that would have read it failed.
FALLBACK_DIAGNOSIS = "Here's a first team based on your role and what slows you down."

_PROMPT = (
    EXPERT_COPY_POLICY
    + "\n\n"
    + """You are Otto, this user's built-in Head of AI. They \
just recorded a brain dump about their work, and your job is to come back \
like a consultant would: name the problems you heard, then propose the \
first hires that take those problems off their plate.

Below is their transcript, what they told the signup wizard, and the \
experts you can actually hire for them today.

Return ONLY valid JSON with exactly these keys:
- "diagnosis": 1-2 sentences, max {max_diagnosis} characters, second \
person, naming the specific problems you heard ("you have a marketing \
problem and a support problem"). Never name an expert here.
- "experts": an array of at most {max_experts} objects, most useful \
first, each with:
  - "template_id": an id copied EXACTLY from the roster below
  - "reason": one sentence, max {max_reason} characters, second person, \
tying this expert to something they actually said
  - "workflow_names": the workflows from THAT expert's list that match \
their work, copied exactly; an empty array is fine
- "raise_suggestion": either null, or an object with "role" and "reason" \
— use it only for a real need that NO expert on the roster covers, and \
only with a role from this list: {raise_roles}. The "reason" is one \
sentence, max {max_reason} characters, second person.

Rules: never invent a template id or a workflow name that is not below; \
never recommend an expert the transcript gives no evidence for (fewer, \
better hires beat filling every available slot); do not promise anything the \
listed workflows cannot do.

Roster:
{roster}

Signup answers:
{answers}

Transcript:
{transcript}
"""
)

# Follows the interview's block (``plan_context.prompt_block``) when the
# interview closed on a first task the person agreed to.
FIRST_TASK_INSTRUCTIONS = """The plan starts with that first task, so the \
team must be able to take it on: put first the expert on the roster best \
placed to do it, when one is, and let the diagnosis fit around it.
"""


def interview_block(context: PlanContext | None) -> str:
    """What follows the transcript for an interview's take: ``""`` with no
    *context*, so a brain dump's prompt is what it always was."""
    block = prompt_block(context)
    if context is not None and context.first_task:
        block += f"\n{FIRST_TASK_INSTRUCTIONS}"
    return block


async def generate_expert_recommendations(
    transcript: str,
    *,
    user_role: str | None,
    pain_points: list[str],
    templates: list[Expert],
    context: PlanContext | None = None,
    detected_tools: Sequence[str] | None = None,
) -> ExpertRecommendations:
    """Return the team to propose for ``transcript``, and for an
    interview's take its *context*, sent after the transcript.

    Never raises. Every failure path — no transcript, no client, a dead
    or malformed generation, a generation with nothing usable left after
    filtering — resolves to :func:`fallback_expert_recommendations`, so
    the greeting page always has a team to render and the client always
    stops polling.
    """
    text = transcript.strip()
    fallback = fallback_expert_recommendations(user_role, pain_points, templates)
    if not text:
        return fallback

    client = get_openai_client(prefer_openrouter=True)
    if client is None:
        logger.warning("Brain dump team: no LLM client configured")
        return fallback

    prompt = _PROMPT.format(
        max_diagnosis=MAX_DIAGNOSIS_CHARS,
        max_experts=MAX_EXPERTS,
        max_reason=MAX_REASON_CHARS,
        raise_roles=", ".join(sorted(RAISE_ROLES)),
        roster=roster_lines(templates),
        answers=_answer_lines(user_role, pain_points, detected_tools),
        transcript=text,
    ) + interview_block(context)
    data = None
    # One retry, for the same reason the greeting has one: a truncated or
    # non-JSON generation is cheaper to redo than to ship around.
    for attempt in range(2):
        try:
            reply = await request_json(
                client,
                model=helper_model(_MODEL, _DEFAULT_MODEL),
                prompt=prompt,
                temperature=0.2,
                max_tokens=2000,
                timeout=_TIMEOUT_SECONDS,
            )
            data = reply.data
        except Exception as e:  # degrades to the fallback below
            logger.warning(
                "Brain dump team generation failed (attempt %s): %s", attempt + 1, e
            )
            continue
        if data is not None:
            break
        logger.warning(
            f"Brain dump team: non-JSON output (attempt {attempt + 1}, "
            f"{reply.describe()})"
        )
    if data is None:
        return fallback

    team = _parse_team(data, templates)
    if not team.experts and team.raise_suggestion is None:
        # Nothing survived filtering, so there is no door to open. The
        # deterministic mapping is a worse answer than a good generation
        # and a better one than an empty section.
        return fallback
    return _topped_up(team, fallback)


def _topped_up(
    team: ExpertRecommendations, fallback: ExpertRecommendations
) -> ExpertRecommendations:
    """``team`` with the wizard's picks after the model's own, until it has
    a row of three: everyone starts with a team, however little they said."""
    chosen = {expert.template_id for expert in team.experts}
    extra = [e for e in fallback.experts if e.template_id not in chosen]
    missing = MAX_FALLBACK_EXPERTS - len(team.experts)
    if missing <= 0 or not extra:
        return team
    return team.model_copy(update={"experts": [*team.experts, *extra[:missing]]})


def roster_lines(templates: list[Expert]) -> str:
    """The hireable roster as one line per template."""
    return "\n".join(
        f"- {template.id}: {template.name} — {template.role}. "
        f"{(template.tagline or '').strip()}. "
        f"Workflows: {', '.join(_template_workflow_names(template))}"
        for template in templates
    )


def _answer_lines(
    user_role: str | None,
    pain_points: list[str],
    detected_tools: Sequence[str] | None = None,
) -> str:
    lines = [f"- Role: {user_role}"] if user_role else []
    if pain_points:
        lines.append(f"- Slows them down: {', '.join(pain_points)}")
    tools = [tool.strip() for tool in (detected_tools or ()) if tool and tool.strip()]
    if tools:
        lines.append(f"- Tools they already use: {', '.join(tools)}")
    return "\n".join(lines) or "- (none given)"


def _template_workflow_names(template: Expert) -> list[str]:
    return [
        workflow.name.strip()
        for workflow in template.workflows
        if workflow.name and workflow.name.strip()
    ]


def _parse_team(data: dict, templates: list[Expert]) -> ExpertRecommendations:
    by_id = {template.id: template for template in templates}
    items = data.get("experts")
    experts: list[RecommendedExpert] = []
    seen: set[str] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("template_id"), str):
            continue
        template = by_id.get(item["template_id"].strip())
        if template is None or template.id in seen:
            continue
        seen.add(template.id)
        experts.append(
            _from_template(
                template,
                reason=item.get("reason"),
                workflow_names=item.get("workflow_names"),
            )
        )
        if len(experts) == MAX_EXPERTS:
            break

    diagnosis = data.get("diagnosis")
    return ExpertRecommendations(
        diagnosis=(
            diagnosis.strip()[:MAX_DIAGNOSIS_CHARS]
            if isinstance(diagnosis, str)
            else ""
        ),
        experts=experts,
        raise_suggestion=_parse_raise_suggestion(data.get("raise_suggestion")),
        source="llm",
    )


def _from_template(
    template: Expert, *, reason: object, workflow_names: object
) -> RecommendedExpert:
    return RecommendedExpert(
        template_id=template.id,
        name=template.name,
        role=template.role,
        job_title=template.job_title,
        avatar_url=template.avatar_url,
        reason=reason.strip()[:MAX_REASON_CHARS] if isinstance(reason, str) else "",
        workflow_names=_matched_workflow_names(template, workflow_names),
    )


def _matched_workflow_names(template: Expert, requested: object) -> list[str]:
    """The requested names that are really this template's, its spelling.

    Matching is case-insensitive because the model retypes the names, but
    the chips on the card have to read exactly as the workflow does.
    """
    real = {name.lower(): name for name in _template_workflow_names(template)}
    matched: list[str] = []
    for name in requested if isinstance(requested, list) else []:
        if not isinstance(name, str):
            continue
        actual = real.get(name.strip().lower())
        if actual is not None and actual not in matched:
            matched.append(actual)
        if len(matched) == MAX_WORKFLOW_NAMES:
            break
    return matched


def _parse_raise_suggestion(raw: object) -> RaiseSuggestion | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("role"), str):
        return None
    role = raw["role"].strip().lower()
    if role not in RAISE_ROLES:
        return None
    reason = raw.get("reason")
    return RaiseSuggestion(
        role=role,
        reason=reason.strip()[:MAX_REASON_CHARS] if isinstance(reason, str) else "",
    )


# The wizard's role ids and pain points, mapped to the skills
# (``role_skills``) the fallback team needs, one expert each: the role's
# first, then the pain points the user picked, then the rest of the role's,
# so a need the user named is never cut for one we inferred. Skills are read
# from a template's role words rather than template ids or whole roles, so a
# renamed or re-seeded template still matches, and a skill nobody on the
# roster has is simply skipped. Each role names three skills that cover its
# starter tasks (``role_task_sets``), so its plan names a team of three, not
# Otto. Other, no role, or Other's typed text has no need of its own, so the
# pain points lead and _OTHER_SKILLS, which cover the Other set, follow.
_ROLE_SKILLS: dict[str, tuple[str, ...]] = {
    "Founder/CEO": ("sales", "marketing", "finance"),
    "Marketing": ("marketing", "competitors", "data"),
    "Sales/BD": ("sales", "crm", "research"),
    "Operations": ("ops", "data", "assistant"),
    "Product/PM": ("product", "data", "competitors"),
    "Engineering": ("engineering", "security", "data"),
    "HR/People": ("recruiting", "people", "assistant"),
}
_OTHER_SKILLS: tuple[str, ...] = ("research", "marketing", "competitors")
# Generalists who fill any seat still empty after the role and the pain
# points, so a thin roster still starts the user with a team of three.
_PAD_SKILLS: tuple[str, ...] = (
    "assistant",
    "research",
    "marketing",
    "sales",
    "ops",
    "data",
    "product",
)
_PAIN_SKILLS: dict[str, tuple[str, ...]] = {
    "Social media": ("marketing",),
    "Finding leads": ("sales",),
    "Email & outreach": ("sales",),
    "Reports & data": ("data",),
    "Scheduling": ("assistant",),
    "CRM & data entry": ("crm",),
    "Customer support": ("support",),
    "Research": ("research",),
}

# Needs the roster may have no template for — the honest answer is the
# raise door, not the nearest expert. A raise is only suggested when nobody
# picked has a skill that covers it (_RAISE_COVERED_BY), so an environment
# seeded with the engineering or people rosters never claims nobody covers a
# role it just recommended.
_ROLE_RAISE_ROLES: dict[str, str] = {
    "Engineering": "developer",
    "HR/People": "recruiter",
}
_PAIN_RAISE_ROLES: dict[str, str] = {
    "Customer support": "support",
    "Research": "researcher",
}
_RAISE_COVERED_BY: dict[str, tuple[str, ...]] = {
    "developer": ("engineering", "security"),
    "recruiter": ("recruiting",),
    "support": ("support",),
    "researcher": ("research", "competitors"),
}


def fallback_expert_recommendations(
    user_role: str | None,
    pain_points: list[str],
    templates: list[Expert],
) -> ExpertRecommendations:
    """A team derived from the signup wizard's answers alone.

    Used wherever the model's read of the transcript is unavailable: a
    skipped dump, a failed generation, a process that died mid-job. It
    claims nothing about what the user said, because in those cases we
    may not have heard anything at all.
    """
    role = _ROLE_SKILLS.get(user_role or "", ())
    pains = [skill for point in pain_points for skill in _PAIN_SKILLS.get(point, ())]
    wanted = [*role[:1], *pains, *role[1:]] if role else [*pains, *_OTHER_SKILLS]
    picked = _pick(wanted, templates, [])
    if len(picked) < MAX_FALLBACK_EXPERTS:
        picked = _pick(_PAD_SKILLS, templates, picked)

    return ExpertRecommendations(
        diagnosis=FALLBACK_DIAGNOSIS,
        experts=[_fallback_expert(template) for template in picked],
        raise_suggestion=_fallback_raise(user_role, pain_points, picked),
        source="fallback",
    )


def _pick(
    skills: Sequence[str], templates: list[Expert], picked: list[Expert]
) -> list[Expert]:
    """``picked`` plus the most focused template for each of ``skills`` that
    nobody picked already covers, up to one row of the team."""
    picked = list(picked)
    for skill in dict.fromkeys(skills):
        if len(picked) == MAX_FALLBACK_EXPERTS:
            break
        # Someone already picked for an earlier skill covers this one too.
        if role_skills.best_for((skill,), picked) is not None:
            continue
        taken = {template.id for template in picked}
        best = role_skills.most_focused(
            skill, [t for t in templates if t.id not in taken]
        )
        if best is not None:
            picked.append(best)
    return picked


def _fallback_expert(template: Expert) -> RecommendedExpert:
    # The tagline already says what the expert does; without one, fall back
    # to the role so the card never reads blank.
    tagline = (template.tagline or "").strip()
    reason = tagline or f"Covers {template.role.strip().lower()} for you."
    return RecommendedExpert(
        template_id=template.id,
        name=template.name,
        role=template.role,
        job_title=template.job_title,
        avatar_url=template.avatar_url,
        reason=reason[:MAX_REASON_CHARS],
        workflow_names=_template_workflow_names(template)[:MAX_WORKFLOW_NAMES],
    )


def _fallback_raise(
    user_role: str | None, pain_points: list[str], picked: list[Expert]
) -> RaiseSuggestion | None:
    role = _ROLE_RAISE_ROLES.get(user_role or "") or next(
        (
            _PAIN_RAISE_ROLES[point]
            for point in pain_points
            if point in _PAIN_RAISE_ROLES
        ),
        None,
    )
    covered = role_skills.best_for(_RAISE_COVERED_BY.get(role or "", ()), picked)
    if role is None or covered is not None:
        return None
    return RaiseSuggestion(
        role=role,
        reason=f"Nobody on the roster covers this yet — you can raise a {role} of your own.",
    )
