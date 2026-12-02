DEFAULT_LLM_MODEL = "gpt-6-luna"

# Models a ``GRAPHITI_*_MODEL`` setting can still name that OpenAI shuts down
# on 2027-01-14 (``gpt-4.1-mini`` was the default before #15656). The memory
# code runs ``DEFAULT_LLM_MODEL``, OpenAI's listed replacement, in their place.
RETIRED_LLM_MODELS = frozenset(
    {
        "gpt-4.1",
        "gpt-4.1-2025-04-14",
        "gpt-4.1-mini",
        "gpt-4.1-mini-2025-04-14",
        "gpt-4o",
        "gpt-4o-2024-08-06",
        "gpt-4o-2024-11-20",
        "gpt-4o-mini",
        "gpt-4o-mini-2024-07-18",
    }
)


def _bare_model(model: str) -> str:
    # An OpenRouter variant (``gpt-6-luna:nitro``) is the same model.
    return model.removeprefix("openai/").split(":", 1)[0]


def is_luna_model(model: str) -> bool:
    return _bare_model(model) == DEFAULT_LLM_MODEL


def is_retired_model(model: str) -> bool:
    return _bare_model(model) in RETIRED_LLM_MODELS


def is_reasoning_model(model: str) -> bool:
    """A model OpenAI refuses ``temperature`` on and sends ``reasoning`` to."""
    return _bare_model(model).startswith(("gpt-5", "gpt-6", "o1", "o3"))
