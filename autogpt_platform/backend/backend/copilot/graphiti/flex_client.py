"""Graphiti LLM client that runs on OpenAI's flex tier.

Extends AutoGPT's ``GraphitiOpenAIClient`` compatibility adapter to inject
``service_tier="flex"`` on every underlying LLM call. Used by the
nightly community-rebuild path: ~50% discount, best-effort latency
(worst-case ~15min queue) — acceptable for scheduled non-interactive
work, not for live chat ingest.

``service_tier`` rides through ``extra_body`` so the same client works
against both backends:

- **OpenAI native** picks the param off the request body and routes
  the call onto the flex queue.
- **OpenRouter** forwards ``extra_body`` keys to the upstream model,
  reaching the same flex tier for OpenAI/Google-backed models and
  silently ignoring it for providers without a flex equivalent.

We intentionally do NOT pass ``service_tier`` as a top-level SDK
kwarg — the openai-python SDK doesn't expose it as a typed kwarg on
every release, so ``extra_body`` is the forward-compatible path
(mirrors what ``backend.util.llm.providers._call_openai_responses``
does).
"""

from .llm_client import GraphitiOpenAIClient


class FlexOpenAIClient(GraphitiOpenAIClient):
    """``GraphitiOpenAIClient`` with every call on OpenAI's flex tier."""

    SERVICE_TIER = "flex"
