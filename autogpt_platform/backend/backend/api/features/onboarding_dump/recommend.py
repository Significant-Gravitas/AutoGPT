"""Provider recommendations from the brain-dump transcript.

Runs as its own background job beside the greeting pipeline — the two are
deliberately decoupled so a slow or failed recommendation never delays the
greeting, and vice versa. The model sees the transcript plus the live
provider registry and the MCP catalog's services, and picks the handful
worth connecting first; anything it hallucinates outside them is dropped.
"""

import logging
import os
import re

from backend.api.features.onboarding_dump.models import RecommendedProvider
from backend.api.features.onboarding_dump.providers import (
    catalog_services,
    known_providers,
    provider_lines,
)
from backend.api.features.onboarding_dump.structured import request_json
from backend.util.clients import get_openai_client, helper_model

logger = logging.getLogger(__name__)

# Picking six ids off a list is a matching task, not a writing one, and
# the onboarding loading screen holds the user until it answers — so this
# runs on the fast model rather than the one that writes the greeting.
_DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
_MODEL = os.environ.get("BRAIN_DUMP_RECOMMEND_MODEL", _DEFAULT_MODEL)
_TIMEOUT_SECONDS = 30

MAX_RECOMMENDATIONS = 6
MAX_REASON_CHARS = 140

_PROMPT = """A new user just recorded a spoken brain dump about their work. \
Below is their transcript and the list of integration providers this \
platform can connect to.

Pick the providers this specific user should connect first, based only on \
tools and workflows they actually mentioned or clearly implied. Return ONLY \
valid JSON with exactly one key, "providers": an array of at most \
{max_recommendations} objects, most useful first, each with:
- "provider": a provider id copied EXACTLY from the list below
- "named_as": the user's own words for that service, copied from the \
transcript, or null when they only described work it could do
- "reason": one short sentence (max 100 characters), second person, tying \
the provider to something they said

Rules: never invent a provider id that is not in the list; skip generic \
picks the transcript gives no evidence for; when they named a service that \
is not in the list, never offer a rival in its place; an id starting with \
"mcp_" is a service people already have an account with, so give one only \
when the user named that service, in any spelling or language; for work they \
described without naming a service, give only ids that do not start with \
"mcp_"; an empty array is a valid answer for a thin transcript.

Providers:
{providers}

Transcript:
{transcript}
"""


async def generate_recommendations(transcript: str) -> list[RecommendedProvider]:
    """Return the model's provider picks for ``transcript``.

    Never raises: any failure returns an empty list, which the caller
    still persists — "no recommendations" is a valid, final result.
    """
    text = transcript.strip()
    if not text:
        return []

    client = get_openai_client(prefer_openrouter=True)
    if client is None:
        logger.warning("Brain dump recommendations: no LLM client configured")
        return []

    known = known_providers()
    services = catalog_services(known)
    prompt = _PROMPT.format(
        max_recommendations=MAX_RECOMMENDATIONS,
        providers=provider_lines({**known, **services}),
        transcript=text,
    )
    try:
        reply = await request_json(
            client,
            model=helper_model(_MODEL, _DEFAULT_MODEL),
            prompt=prompt,
            temperature=0.2,
            max_tokens=1000,
            timeout=_TIMEOUT_SECONDS,
        )
    except Exception as e:  # background job, empty list is fine
        logger.warning("Brain dump recommendation generation failed: %s", e)
        return []

    if reply.data is None:
        logger.warning(
            f"Brain dump recommendation: non-JSON output ({reply.describe()})"
        )
    return _parse_recommendations(
        reply.data, known=set(known), services=set(services), transcript=text
    )


def _parse_recommendations(
    data: object, *, known: set[str], services: set[str], transcript: str
) -> list[RecommendedProvider]:
    """The picks in *data* worth keeping.

    One of the catalog's *services* counts only with the words the user named
    it by. The model fills a list this long with services that would suit the
    work, and connecting one takes an account the user may not have.
    """
    items = data.get("providers") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    seen: set[str] = set()
    recommendations = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("provider"), str):
            continue
        provider = item["provider"].strip()
        if provider in seen or not (
            provider in known
            or (provider in services and _quotes(item.get("named_as"), transcript))
        ):
            continue
        seen.add(provider)
        reason = item.get("reason")
        recommendations.append(
            RecommendedProvider(
                provider=provider,
                reason=(
                    reason.strip()[:MAX_REASON_CHARS] if isinstance(reason, str) else ""
                ),
            )
        )
        if len(recommendations) == MAX_RECOMMENDATIONS:
            break
    return recommendations


def _quotes(words: object, transcript: str) -> bool:
    """Whether *words* stand in *transcript*, whatever their case, spacing
    and punctuation: "Ship-Rocket" for "ship rocket", but not "Kit" for
    "kitchen". Only Latin letters mark a word's edge, since a name can stand
    right against the characters around it in Chinese."""
    if not isinstance(words, str):
        return False
    letters = [re.escape(char) for char in words.casefold() if char.isalnum()]
    if not letters:
        return False
    spelled = r"[\W_]*".join(letters)
    return bool(
        re.search(rf"(?<![a-z0-9]){spelled}(?![a-z0-9])", transcript.casefold())
    )
