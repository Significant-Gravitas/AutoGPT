"""
LLM-powered block simulator for dry-run execution.

When dry_run=True, instead of calling the real block, this module
role-plays the block's execution using an LLM.  For most blocks no real
API calls or side effects occur.

Special cases (no LLM simulation needed):
  - OrchestratorBlock executes for real with the platform's simulation model
    (iterations capped to 1).  Uses the platform OpenRouter key so no user
    credentials are required.  Falls back to LLM simulation if the platform
    key is unavailable.
  - AgentExecutorBlock executes for real so it can spawn child graph executions
    (whose blocks are then simulated).  No credentials needed.
  - AgentInputBlock (and all subclasses) and AgentOutputBlock are pure
    passthrough -- they forward their input values directly.
  - MCPToolBlock is simulated via the generic LLM prompt (with run() source code).

OrchestratorBlock and AgentExecutorBlock are handled in manager.py via
``prepare_dry_run``.

The LLM simulation is grounded by:
  - Block name and description
  - Input/output schemas (from block.input_schema.jsonschema() / output_schema.jsonschema())
  - The block's run() source code (via inspect.getsource)
  - The actual input values

Inspired by https://github.com/Significant-Gravitas/agent-simulator
"""

import inspect
import json
import logging
import math
from collections.abc import AsyncGenerator, Callable
from typing import Any

import jsonschema
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam

from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.blocks.llm import LLMModel
from backend.blocks.orchestrator import ExecutionMode, OrchestratorBlock
from backend.copilot.org_cost_context import attributed_usage
from backend.copilot.token_tracking import persist_and_record_usage
from backend.data.entitlement_limits import platform_spend_refusal
from backend.data.model import NodeExecutionStats
from backend.util.clients import get_openai_client, openrouter_helper_cost_provider
from backend.util.json import bounded_validator_class

logger = logging.getLogger(__name__)


# Default simulator model — Gemini 2.5 Flash-Lite via OpenRouter.  The
# choice is forced by three independent routing constraints; Flash-Lite
# is the smallest enum member that satisfies all three:
#
# 1. **LLM-simulation path** (``_call_llm_for_simulation``) calls
#    OpenRouter's OpenAI-compat endpoint with
#    ``response_format=json_object`` and ``json.loads()`` the response.
#    Claude via OR's OpenAI-compat wraps JSON in markdown code fences
#    (```​``json\\n{...}\\n``​```) even when JSON mode is requested
#    — ``json.loads`` trips on the leading backtick with
#    ``Expecting value: line 1 column 1 (char 0)``.  Gemini emits raw JSON.
# 2. **Orchestrator BUILT_IN dry-run path** (``llm.llm_call``) dispatches
#    on ``llm_model.metadata.provider``, not credential type.  A Claude
#    default would land in the Anthropic-Python-SDK branch against
#    ``api.anthropic.com`` with the platform OR key → 401.  Gemini has
#    ``metadata.provider == "open_router"`` so dispatch routes through
#    the OpenRouter branch correctly.
# 3. **Orchestrator EXTENDED_THINKING dry-run path** would impose
#    ``model.value.startswith("claude")`` (orchestrator.py SDK guard) —
#    Flash-Lite would fail that check, which is why we override
#    ``execution_mode`` to BUILT_IN below regardless of user choice.
#
# Configurable via ``ChatConfig.simulation_model``
# (``CHAT_SIMULATION_MODEL`` env var); overrides must satisfy
# constraints (1) and (2).
_DEFAULT_SIMULATOR_MODEL = LLMModel.GEMINI_2_5_FLASH_LITE.value

# OpenRouter-specific extra_body flag that embeds the real generation cost on
# the response usage object.  Same shape used by the baseline copilot service
# and web_search tool — keep the three aligned.
_OPENROUTER_INCLUDE_USAGE_COST: dict[str, Any] = {"usage": {"include": True}}


def _simulator_model() -> str:
    try:
        # Reuse the module-level ChatConfig singleton from copilot.sdk.env
        # rather than constructing a fresh one — the validator chain runs
        # at import time, so a per-call ``ChatConfig()`` re-reads ``.env``
        # and re-runs every model_validator on every dry-run turn.
        from backend.copilot.sdk.env import config as chat_cfg  # noqa: PLC0415

        return chat_cfg.simulation_model or _DEFAULT_SIMULATOR_MODEL
    except Exception:
        return _DEFAULT_SIMULATOR_MODEL


_TEMPERATURE = 0.2
_MAX_JSON_RETRIES = 5
_MAX_INPUT_VALUE_CHARS = 20000
_COMMON_CRED_KEYS = frozenset({"credentials", "api_key", "token", "secret"})


def _truncate_value(value: Any) -> Any:
    """Recursively truncate long strings anywhere in a value."""
    if isinstance(value, str):
        return (
            value[:_MAX_INPUT_VALUE_CHARS] + "... [TRUNCATED]"
            if len(value) > _MAX_INPUT_VALUE_CHARS
            else value
        )
    if isinstance(value, dict):
        return {k: _truncate_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate_value(item) for item in value]
    return value


def _truncate_input_values(input_data: dict[str, Any]) -> dict[str, Any]:
    """Recursively truncate long string values so the prompt doesn't blow up."""
    return {k: _truncate_value(v) for k, v in input_data.items()}


_MAX_SCHEMA_JSON_CHARS = 6000


def _truncate_schema_json(schema: dict[str, Any]) -> str:
    """Compact-dump a JSON schema for the prompt, truncating oversized ones."""
    dumped = json.dumps(schema)
    if len(dumped) > _MAX_SCHEMA_JSON_CHARS:
        return dumped[:_MAX_SCHEMA_JSON_CHARS] + "... [TRUNCATED]"
    return dumped


def _describe_schema_pins(schema: dict[str, Any]) -> str:
    """Format output pins as a bullet list for the prompt."""
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    lines = []
    for pin_name, pin_schema in properties.items():
        pin_type = pin_schema.get("type", "any")
        req = "required" if pin_name in required else "optional"
        lines.append(f"- {pin_name}: {pin_type} ({req})")
    return "\n".join(lines) if lines else "(no output pins defined)"


# ---------------------------------------------------------------------------
# Shared LLM call helper
# ---------------------------------------------------------------------------


@attributed_usage(org_param="org_id")
async def _call_llm_for_simulation(
    system_prompt: str,
    user_prompt: str,
    *,
    label: str = "simulate",
    user_id: str | None = None,
    org_id: str | None = None,
    output_validator: Callable[[dict[str, Any]], list[str]] | None = None,
) -> dict[str, Any]:
    """Send a simulation prompt to the LLM and return the parsed JSON dict.

    Handles client acquisition, retries on invalid JSON, logging, and platform
    cost tracking.  The dry-run simulator calls OpenRouter on the platform's
    key rather than a user's own API credentials, so the triggering
    ``user_id``'s allowance is checked first and every response is recorded
    against its rate-limit counter via ``persist_and_record_usage`` (same rails
    as every copilot turn).

    When *output_validator* is provided, parsed outputs that fail it are fed
    back to the LLM as a correction message and retried within the same
    retry budget.  If retries run out, the last parsed output is returned
    anyway (a structurally imperfect simulation beats failing the dry run).

    Raises:
        RuntimeError: If no LLM client is available, or the user's allowance
            is used up.
        ValueError: If all retry attempts are exhausted without parseable JSON.
    """
    if refusal := await platform_spend_refusal(user_id, org_id, surface="block"):
        raise RuntimeError(f"[SIMULATOR ERROR — NOT A BLOCK FAILURE] {refusal}")
    client = get_openai_client(prefer_openrouter=True)
    if client is None:
        raise RuntimeError(
            "[SIMULATOR ERROR — NOT A BLOCK FAILURE] No LLM client available. "
            "Set OPEN_ROUTER_API_KEY (cloud) or CHAT_USE_LOCAL=true with "
            "CHAT_BASE_URL + CHAT_API_KEY (local). See "
            "docs/platform/copilot-local-llm.md."
        )

    # ``_OPENROUTER_INCLUDE_USAGE_COST`` is OpenRouter-specific
    # (``{"usage": {"include": True}}``). Cloud OpenAI ignores unknown
    # body keys; stricter local OpenAI-compat backends (LiteLLM proxy
    # with strict mode, some vLLM configs) reject them. Mirror the
    # ``baseline/service.py`` policy: only send when actually routing
    # through OpenRouter.
    #
    # Local backends govern their own context window at launch (e.g.
    # OLLAMA_CONTEXT_LENGTH), so we send no per-request num_ctx hint —
    # Ollama's OpenAI shim ignores ``options.num_ctx`` anyway.
    from backend.copilot.sdk.env import config as chat_cfg

    if chat_cfg.transport.name == "local":
        extra_body: dict[str, Any] = {}
    else:
        # Shallow-copy the constant rather than sharing the reference — see
        # the matching pattern in ``baseline/service.py`` and
        # ``activity_status_generator.py``. Defends against intermediate
        # layers ever mutating ``extra_body`` and corrupting the shared
        # module-level dict for every future call.
        extra_body = dict(_OPENROUTER_INCLUDE_USAGE_COST)

    model = _simulator_model()
    last_error: Exception | None = None
    last_parsed: dict[str, Any] | None = None
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for attempt in range(_MAX_JSON_RETRIES):
        try:
            response = await client.chat.completions.create(
                model=model,
                temperature=_TEMPERATURE,
                response_format={"type": "json_object"},
                messages=messages,
                extra_body=extra_body,
            )
            # Recorded before parsing: an unusable response was still paid for.
            usage = response.usage
            if usage is not None:
                logger.debug(
                    "simulate(%s): attempt=%d tokens=%d/%d",
                    label,
                    attempt + 1,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                )
            else:
                logger.debug(
                    "simulate(%s): attempt=%d usage unavailable", label, attempt + 1
                )

            await _track_simulator_cost(
                usage=usage,
                user_id=user_id,
                model=model,
                # Routes through ``get_openai_client(prefer_openrouter=True)``, so a
                # non-local call physically hits OpenRouter regardless of the chat
                # transport identity — label it accordingly (not ``cost_log_provider``,
                # which would mislabel subscription / direct_anthropic as ``anthropic``).
                provider=openrouter_helper_cost_provider(),
            )
            if not response.choices:
                raise ValueError("LLM returned empty choices array")
            raw = response.choices[0].message.content or ""
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"LLM returned non-object JSON: {raw[:200]}")

            schema_problems = output_validator(parsed) if output_validator else []
            if schema_problems:
                last_parsed = parsed
                last_error = ValueError(
                    f"simulated output failed schema validation: {schema_problems}"
                )
                logger.warning(
                    f"simulate({label}): schema mismatch on attempt "
                    f"{attempt + 1}/{_MAX_JSON_RETRIES}: {schema_problems}"
                )
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "Your simulated output does not conform to the "
                            "block's output schema:\n- "
                            + "\n- ".join(schema_problems)
                            + "\nRespond again with a single corrected JSON "
                            "object that conforms to the output schema."
                        ),
                    },
                ]
                continue

            return parsed

        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            logger.warning(
                "simulate(%s): JSON parse error on attempt %d/%d: %s",
                label,
                attempt + 1,
                _MAX_JSON_RETRIES,
                e,
            )
        except Exception as e:
            last_error = e
            logger.error("simulate(%s): LLM call failed: %s", label, e, exc_info=True)
            break

    if last_parsed is not None:
        # Schema-conformance retries ran out but we do have parseable output:
        # a structurally imperfect simulation beats failing the whole dry run.
        logger.warning(
            f"simulate({label}): returning schema-non-conformant output "
            f"after {_MAX_JSON_RETRIES} attempts: {last_error}"
        )
        return last_parsed

    msg = (
        f"[SIMULATOR ERROR — NOT A BLOCK FAILURE] Failed after {_MAX_JSON_RETRIES} "
        f"attempts: {last_error}"
    )
    logger.error(
        "simulate(%s): all retries exhausted; last_error=%s", label, last_error
    )
    raise ValueError(msg)


def _extract_cost_usd(usage: CompletionUsage | None) -> float | None:
    """Return the provider-reported USD cost on the response usage object.

    OpenRouter attaches a ``cost`` field to the OpenAI-compatible usage object
    when the request body includes ``usage: {"include": True}``.  The typed
    ``CompletionUsage`` does not declare it, so we read it off ``model_extra``
    (pydantic v2's container for extras) to keep access fully typed — no
    ``getattr``.  Mirrors ``backend.copilot.tools.web_search._extract_cost_usd``
    and ``backend.copilot.baseline.service._extract_usage_cost``; keep the
    three in sync.
    """
    if usage is None:
        return None
    extras = usage.model_extra or {}
    if "cost" not in extras:
        return None
    raw = extras["cost"]
    if raw is None:
        logger.error("[simulator] usage.cost is present but null")
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.error("[simulator] usage.cost is not numeric: %r", raw)
        return None
    if not math.isfinite(val) or val < 0:
        logger.error("[simulator] usage.cost is non-finite or negative: %r", val)
        return None
    return val


async def _track_simulator_cost(
    *,
    usage: CompletionUsage | None,
    user_id: str | None,
    model: str,
    provider: str,
) -> None:
    """Record platform cost for a single simulator LLM call.

    The simulator runs outside a copilot ``ChatSession`` — pass ``session=None``
    so ``persist_and_record_usage`` skips the session append but still charges
    the user's rate-limit counter and writes a ``PlatformCostLog`` entry.  No
    user_id means no tracking (e.g. in-process tests that don't plumb one
    through); rate-limit accounting silently no-ops in that case.
    """
    if usage is None:
        return
    cost_usd = _extract_cost_usd(usage)
    try:
        await persist_and_record_usage(
            session=None,
            user_id=user_id,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            log_prefix="[simulator]",
            cost_usd=cost_usd,
            model=model,
            provider=provider,
        )
    except Exception as exc:
        logger.warning("[simulator] usage tracking failed: %s", exc)


async def track_dry_run_block_cost(
    stats: NodeExecutionStats,
    *,
    user_id: str,
    model: str | None,
    org_id: str | None = None,
) -> None:
    """Record what a block that ran for real on the platform's key spent.

    The ``prepare_dry_run`` counterpart of ``_track_simulator_cost``: the
    OrchestratorBlock's usage lands on its execution stats, and a dry run skips
    the credit reconciliation that would otherwise account for it. It counts
    in the counters of the run's organization (*org_id*), the allowance the
    run was checked against.
    """
    try:
        await persist_and_record_usage(
            session=None,
            user_id=user_id,
            org_id=org_id,
            prompt_tokens=stats.input_token_count,
            completion_tokens=stats.output_token_count,
            cache_read_tokens=stats.cache_read_token_count,
            cache_creation_tokens=stats.cache_creation_token_count,
            log_prefix="[simulator]",
            cost_usd=stats.provider_cost,
            model=model,
            provider="open_router",
        )
    except Exception as exc:
        logger.warning(f"[simulator] usage tracking failed: {exc}")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_simulation_prompt(block: Any, input_data: dict[str, Any]) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for block simulation."""
    input_schema = block.input_schema.jsonschema()
    output_schema = block.output_schema.jsonschema()

    input_pins = _describe_schema_pins(input_schema)
    output_pins = _describe_schema_pins(output_schema)
    output_properties = list(output_schema.get("properties", {}).keys())
    # Build a separate list for the "MUST include" instruction that excludes
    # "error" — the prompt already tells the LLM to OMIT the error pin unless
    # simulating a logical error.  Including it in "MUST include" is contradictory.
    required_output_properties = [k for k in output_properties if k != "error"]

    block_name = getattr(block, "name", type(block).__name__)
    block_description = getattr(block, "description", "No description available.")

    # Include the block's run() source code so the LLM knows exactly how
    # inputs are transformed to outputs.  Truncate to avoid blowing up the
    # prompt for very large blocks.
    try:
        run_source = inspect.getsource(block.run)
        if len(run_source) > _MAX_INPUT_VALUE_CHARS:
            run_source = run_source[:_MAX_INPUT_VALUE_CHARS] + "\n# ... [TRUNCATED]"
    except (TypeError, OSError):
        run_source = ""

    implementation_section = ""
    if run_source:
        implementation_section = (
            "\n## Block Implementation (run function source code)\n"
            "```python\n"
            f"{run_source}\n"
            "```\n"
        )

    system_prompt = f"""You are simulating the execution of a software block called "{block_name}".

## Block Description
{block_description}

## Input Schema
{input_pins}

## Output Schema (what you must return)
{output_pins}

Full output JSON Schema — every pin value MUST conform to it, including
nested keys (downstream nodes extract nested fields like `pin_#_subfield`,
so getting the inner structure right matters as much as the top level):
```json
{_truncate_schema_json(output_schema)}
```
{implementation_section}
Your task: given the current inputs, produce realistic simulated outputs for this block.
{"Study the block's run() source code above to understand exactly how inputs are transformed to outputs." if run_source else "Use the block description and schemas to infer realistic outputs."}

Rules:
- Respond with a single JSON object.
- Only include output pins that have meaningful values. Omit pins with no relevant output.
- Assume all credentials and API keys are present and valid. Do not simulate auth failures.
- Generate REALISTIC, useful outputs: real-looking URLs, plausible text, valid data structures.
- Never return empty strings, null, or "N/A" for pins that should have content.
- You MAY simulate logical errors (e.g., invalid input format, unsupported operation) when the inputs warrant it — use the "error" pin for these. But do NOT simulate auth/credential errors.
- Do not include extra keys beyond the defined output pins.

Available output pins: {json.dumps(required_output_properties)}
"""

    # Strip credentials from input so the LLM doesn't see null/empty creds
    # and incorrectly simulate auth failures.  Use the block's schema to
    # detect credential fields when available, falling back to common names.
    try:
        cred_fields = set(block.input_schema.get_credentials_fields())
    except (AttributeError, TypeError):
        cred_fields = set()
    exclude_keys = cred_fields | _COMMON_CRED_KEYS
    safe_inputs = {
        k: v
        for k, v in _truncate_input_values(input_data).items()
        if k not in exclude_keys
    }
    user_prompt = f"## Current Inputs\n{json.dumps(safe_inputs, indent=2)}"

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Public simulation functions
# ---------------------------------------------------------------------------


def _get_platform_openrouter_key() -> str | None:
    """Return the platform's OpenRouter API key, or None if unavailable."""
    try:
        from backend.util.settings import Settings  # noqa: PLC0415

        key = Settings().secrets.open_router_api_key
        return key if key else None
    except Exception:
        return None


def prepare_dry_run(block: Any, input_data: dict[str, Any]) -> dict[str, Any] | None:
    """Prepare *input_data* for a dry-run execution of *block*.

    Returns a **modified copy** of *input_data* for blocks that should execute
    for real with cheap settings, or ``None`` when the block should be
    LLM-simulated instead.

    - **OrchestratorBlock** executes for real with the platform's simulation
      model (iterations capped to 1).  Uses the platform OpenRouter key so no
      user credentials are needed.  Falls back to LLM simulation if the
      platform key is unavailable.
    - **AgentExecutorBlock** executes for real so it can spawn a child graph
      execution.  The child graph inherits ``dry_run=True`` and its blocks
      are simulated.  No credentials are needed.
    """
    if isinstance(block, OrchestratorBlock):
        or_key = _get_platform_openrouter_key()
        if not or_key:
            logger.info(
                "Dry-run: no platform OpenRouter key, "
                "falling back to LLM simulation for OrchestratorBlock"
            )
            return None

        # Dry-run iteration cap: platform pays for simulation tokens, but
        # capping at 1 starves multi-role orchestration patterns (e.g.
        # Advocate/Critic) where the second iteration is the one that
        # proves the wiring actually closes the loop. 3 gives enough rope
        # for the common 2–3 turn patterns while bounding worst-case cost.
        # Honour the agent's configured iteration count, capped at 10 as a
        # safety net against runaway simulation cost.  The earlier cap of 1
        # starved multi-role patterns (Advocate/Critic, propose/critique)
        # where the second iteration is what proves the loop actually
        # closes. ``0`` (a single call) passes through; a negative value
        # ("loop until finished") takes the cap too.
        original = input_data.get("agent_mode_max_iterations", 0)
        max_iters = 10 if original < 0 else min(original, 10)
        # Resolve the configured simulator model (typically an OpenRouter
        # slug like "anthropic/claude-haiku-4-5") to its canonical
        # ``LLMModel.value`` (e.g. "claude-haiku-4-5-20251001").  We have
        # to do this BEFORE injecting into ``input["model"]`` because the
        # block runs through ``validate_data`` → ``jsonschema.validate``
        # before Pydantic gets the value, and the JSON Schema's ``enum``
        # is the literal list of ``LLMModel.value``s — the
        # ``_OPENROUTER_ALIASES`` map in ``LLMModel._missing_`` does NOT
        # surface in the generated schema, so the OR-slug is rejected
        # with ``"'<slug>' is not one of [...]"``.  After this
        # translation, the OrchestratorBlock receives a model identifier
        # that both validators accept; the OR-routing still works
        # because OpenRouter's Anthropic-compat endpoint (which the
        # orchestrator's SDK mode hits when credentials are OPEN_ROUTER)
        # accepts both the snapshot and the OR slug.
        #
        # Fall back to the default if the configured override is malformed
        # or unmapped — an invalid ``CHAT_SIMULATION_MODEL`` env value
        # shouldn't take out every dry-run.  The default is asserted as
        # ``LLMModel``-parseable by ``TestDefaultSimulatorModel``, so the
        # fallback ``LLMModel(_DEFAULT_SIMULATOR_MODEL)`` cannot raise
        # unless someone breaks that pin too.
        configured_sim_model = _simulator_model()
        try:
            sim_model = LLMModel(configured_sim_model).value
        except ValueError:
            logger.warning(
                "Dry-run: invalid simulation model %r; falling back to default %r",
                configured_sim_model,
                _DEFAULT_SIMULATOR_MODEL,
            )
            sim_model = LLMModel(_DEFAULT_SIMULATOR_MODEL).value

        # Keep the original credentials dict in input_data so the block's
        # JSON schema validation passes (validate_data strips None values,
        # making the field absent and failing the "required" check).
        # The actual credentials are injected via extra_exec_kwargs in
        # manager.py using _dry_run_api_key.
        #
        # Force ``execution_mode = BUILT_IN`` for the dry-run, regardless
        # of what the user picked.  With Flash-Lite as the sim model:
        #
        #   - BUILT_IN routes ``llm.llm_call`` to the open_router branch
        #     (dispatch on ``metadata.provider``) → OpenAI SDK against
        #     openrouter.ai with the platform OR key → works.
        #   - EXTENDED_THINKING would hit the SDK subprocess's
        #     ``model.value.startswith("claude")`` guard
        #     (orchestrator.py) and ``ValueError`` immediately — Flash-Lite
        #     is not Claude.
        #
        # Honouring the user's pick of EXTENDED_THINKING would force the
        # sim model back to Claude (Haiku, etc.), which then trips the
        # JSON-mode markdown-wrap on the LLM-simulation path for every
        # *other* block in the same graph.  BUILT_IN sidesteps every
        # path-specific quirk by staying on the simpler OpenAI-SDK-
        # with-tool-calling route — the actual purpose of dry-run is a
        # smoke check, not a perfect mirror of EXTENDED_THINKING.
        return {
            **input_data,
            "agent_mode_max_iterations": max_iters,
            "model": sim_model,
            "execution_mode": ExecutionMode.BUILT_IN.value,
            "_dry_run_api_key": or_key,
        }

    if isinstance(block, AgentExecutorBlock):
        return {**input_data}

    return None


def get_dry_run_credentials(
    input_data: dict[str, Any],
) -> Any | None:
    """Build an ``APIKeyCredentials`` for dry-run OrchestratorBlock execution.

    Returns credentials using the platform's OpenRouter key (injected by
    ``prepare_dry_run``), or ``None`` if not a dry-run override.
    """
    api_key = input_data.pop("_dry_run_api_key", None)
    if not api_key:
        return None

    try:
        from backend.blocks.llm import APIKeyCredentials  # noqa: PLC0415
        from backend.integrations.providers import ProviderName  # noqa: PLC0415

        return APIKeyCredentials(
            id="dry-run-platform",
            provider=ProviderName.OPEN_ROUTER,
            api_key=api_key,
            title="Dry-run simulation",
            expires_at=None,
        )
    except Exception:
        logger.warning("Failed to create dry-run credentials", exc_info=True)
        return None


def _default_for_input_result(result_schema: dict[str, Any], name: str | None) -> Any:
    """Return a type-appropriate sample value for an AgentInputBlock's result pin.

    Typed subclasses (AgentNumberInputBlock, AgentDateInputBlock, etc.)
    declare a specific type/format on their ``result`` output.  When dry-run
    has no user-supplied value, this generates a fallback that matches the
    expected type so downstream validation doesn't fail with a plain string.
    """
    pin_type = result_schema.get("type", "string")
    fmt = result_schema.get("format")

    if pin_type == "integer":
        return 0
    if pin_type == "number":
        return 0.0
    if pin_type == "boolean":
        return False
    if pin_type == "array":
        return []
    if pin_type == "object":
        return {}
    if fmt == "date":
        from datetime import date as _date  # noqa: PLC0415

        return _date.today().isoformat()
    if fmt == "time":
        return "00:00:00"
    # Default: use the block's name as a sample string.
    return name or "sample input"


async def simulate_block(
    block: Any,
    input_data: dict[str, Any],
    *,
    user_id: str | None = None,
    org_id: str | None = None,
) -> AsyncGenerator[tuple[str, Any], None]:
    """Simulate block execution using an LLM.

    All block types (including MCPToolBlock) use the same generic LLM prompt
    which includes the block's run() source code for accurate simulation.

    ``user_id`` is threaded through to platform cost tracking — every dry-run
    LLM call hits the platform's OpenRouter key and is charged against the
    triggering user's rate-limit counter, same rails as copilot turns.

    Note: callers should check ``prepare_dry_run(block, input_data)`` first.
    OrchestratorBlock and AgentExecutorBlock execute for real in dry-run mode
    (see manager.py).

    Yields (output_name, output_data) tuples matching the Block.execute() interface.
    On unrecoverable failure, yields a single ("error", "[SIMULATOR ERROR ...") tuple.
    """
    # Input/output blocks are pure passthrough -- they just forward their
    # input values.  No LLM simulation needed.
    if isinstance(block, AgentInputBlock):
        value = input_data.get("value")
        if value is None:
            # Dry-run with no user input: use first dropdown option or name,
            # then coerce to a type-appropriate fallback so typed subclasses
            # (e.g. AgentNumberInputBlock → int, AgentDateInputBlock → date)
            # don't fail validation with a plain string.
            placeholder = input_data.get("options") or input_data.get(
                "placeholder_values"
            )
            if placeholder and isinstance(placeholder, list) and placeholder:
                value = placeholder[0]
            else:
                result_schema = (
                    block.output_schema.jsonschema()
                    .get("properties", {})
                    .get("result", {})
                )
                value = _default_for_input_result(
                    result_schema, input_data.get("name", "sample input")
                )
        yield "result", value
        return

    if isinstance(block, AgentOutputBlock):
        # Mirror AgentOutputBlock.run(): if a format string is provided,
        # apply Jinja2 formatting and yield only "output"; otherwise yield
        # both "output" (raw value) and "name".
        fmt = input_data.get("format", "")
        value = input_data.get("value")
        name = input_data.get("name", "")
        if fmt:
            try:
                from backend.util.text import TextFormatter  # noqa: PLC0415

                escape_html = input_data.get("escape_html", False)
                formatter = TextFormatter(autoescape=escape_html)
                formatted = await formatter.format_string(fmt, {name: value})
                yield "output", formatted
            except Exception as e:
                yield "output", f"Error: {e}, {value}"
        else:
            yield "output", value
            if name:
                yield "name", name
        return

    output_schema = block.output_schema.jsonschema()
    output_properties: dict[str, Any] = output_schema.get("properties", {})

    system_prompt, user_prompt = build_simulation_prompt(block, input_data)
    label = getattr(block, "name", "?")

    try:
        parsed = await _call_llm_for_simulation(
            system_prompt,
            user_prompt,
            label=label,
            user_id=user_id,
            org_id=org_id,
            output_validator=_make_output_validator(output_schema),
        )

        # Track which pins were yielded so we can fill in missing required
        # ones afterwards — downstream nodes connected to unyielded pins
        # would otherwise stall in INCOMPLETE state.
        yielded_pins: set[str] = set()

        # Yield pins present in the LLM response with meaningful values.
        # We skip None and empty strings but preserve valid falsy values
        # like False, 0, and [].
        for pin_name in output_properties:
            if pin_name not in parsed:
                continue
            value = parsed[pin_name]
            if value is None or value == "":
                continue
            yield pin_name, value
            yielded_pins.add(pin_name)

        # For any required output pins the LLM omitted (excluding "error"),
        # yield a type-appropriate default so downstream nodes still fire.
        required_pins = set(output_schema.get("required", []))
        for pin_name in required_pins - yielded_pins - {"error"}:
            pin_schema = output_properties.get(pin_name, {})
            default = _default_for_schema(pin_schema)
            logger.debug(
                "simulate(%s): filling missing required pin %r with default %r",
                label,
                pin_name,
                default,
            )
            yield pin_name, default

    except (RuntimeError, ValueError) as e:
        yield "error", str(e)


def _make_output_validator(
    output_schema: dict[str, Any],
) -> Callable[[dict[str, Any]], list[str]]:
    """Build a validator that checks simulated outputs against *output_schema*.

    ``required`` is dropped — the simulator legitimately omits pins with no
    meaningful value, and ``simulate_block`` back-fills missing required pins
    with defaults.  What this catches is *structurally wrong* fabrications:
    e.g. a list where the schema declares an object, which silently breaks
    ``pin_#_subfield`` links downstream.  Returns human-readable problems,
    empty when the output conforms.
    """
    relaxed = {**output_schema, "required": []}
    validator = bounded_validator_class(jsonschema.Draft202012Validator)(relaxed)

    def _validate(parsed: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        for err in validator.iter_errors(parsed):
            path = "/".join(str(p) for p in err.absolute_path) or "(root)"
            problems.append(f"{path}: {err.message[:200]}")
            if len(problems) >= 5:
                break
        return problems

    return _validate


def _default_for_schema(pin_schema: dict[str, Any]) -> Any:
    """Return a sensible default value for a JSON schema type."""
    pin_type = pin_schema.get("type", "string")
    if pin_type == "string":
        return ""
    if pin_type == "integer":
        return 0
    if pin_type == "number":
        return 0.0
    if pin_type == "boolean":
        return False
    if pin_type == "array":
        return []
    if pin_type == "object":
        return {}
    return ""
