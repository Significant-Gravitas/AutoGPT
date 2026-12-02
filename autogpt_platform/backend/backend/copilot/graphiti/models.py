DEFAULT_LLM_MODEL = "gpt-6-luna"

# Model families a ``GRAPHITI_*_MODEL`` setting can still name that OpenAI has
# shut down or shuts down on 2027-01-14 (``gpt-4.1-mini`` was the default
# before #15656), matched by prefix so every size and dated snapshot is
# caught. The memory code runs ``DEFAULT_LLM_MODEL``, OpenAI's listed
# replacement, in their place.
RETIRED_LLM_MODEL_PREFIXES = ("gpt-4o", "gpt-4.1")


def _bare_model(model: str) -> str:
    # An OpenRouter variant (``gpt-6-luna:nitro``) is the same model.
    return model.removeprefix("openai/").split(":", 1)[0]


def is_luna_model(model: str) -> bool:
    return _bare_model(model) == DEFAULT_LLM_MODEL


def is_retired_model(model: str) -> bool:
    return _bare_model(model).startswith(RETIRED_LLM_MODEL_PREFIXES)


def is_reasoning_model(model: str) -> bool:
    """A model OpenAI refuses ``temperature`` on and sends ``reasoning`` to."""
    return _bare_model(model).startswith(("gpt-5", "gpt-6", "o1", "o3"))
