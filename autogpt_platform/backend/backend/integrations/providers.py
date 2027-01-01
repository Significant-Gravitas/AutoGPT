from enum import Enum
from typing import Any


class ProviderName(str, Enum):
    """
    Provider names for integrations.

    This enum extends str to accept any string value while maintaining
    backward compatibility with existing provider constants.
    """

    AIML_API = "aiml_api"
    ANTHROPIC = "anthropic"
    ATOMCODE = "atomcode"
    APOLLO = "apollo"
    CODEX = "codex"
    COMPASS = "compass"
    DATABASE = "database"
    DISCORD = "discord"
    D_ID = "d_id"
    E2B = "e2b"
    ELEVENLABS = "elevenlabs"
    FAL = "fal"
    GITHUB = "github"
    GOOGLE = "google"
    GOOGLE_MAPS = "google_maps"
    GROQ = "groq"
    HEYGEN = "heygen"
    HTTP = "http"
    HUBSPOT = "hubspot"
    ENRICHLAYER = "enrichlayer"
    IDEOGRAM = "ideogram"
    JINA = "jina"
    LLAMA_API = "llama_api"
    MCP = "mcp"
    MEDIUM = "medium"
    MEM0 = "mem0"
    MICROSOFT = "microsoft"
    MICROSOFT_365_COPILOT = "microsoft_365_copilot"
    NOTION = "notion"
    NVIDIA = "nvidia"
    OLLAMA = "ollama"
    OPENAI = "openai"
    OPENWEATHERMAP = "openweathermap"
    OPEN_ROUTER = "open_router"
    PINECONE = "pinecone"
    REDDIT = "reddit"
    REPLICATE = "replicate"
    REVID = "revid"
    RMFG = "rmfg"
    SCREENSHOTONE = "screenshotone"
    SLACK = "slack"
    SLANT3D = "slant3d"
    SMARTLEAD = "smartlead"
    SMTP = "smtp"
    STRIPE = "stripe"
    STRIPE_LINK = "stripe_link"
    TELEGRAM = "telegram"
    TWITTER = "twitter"
    TODOIST = "todoist"
    TYPESAFE = "typesafe"
    UNREAL_SPEECH = "unreal_speech"
    V0 = "v0"
    WEBSHARE_PROXY = "webshare_proxy"
    XAI = "xai"
    ZEROBOUNCE = "zerobounce"

    @classmethod
    def _missing_(cls, value: Any) -> "ProviderName":
        """
        Allow any string value to be used as a ProviderName.
        This enables SDK users to define custom providers without
        modifying the enum.
        """
        # Only stored rows carry Python 3.13's "ProviderName.X", and their readers
        # canonicalize it first; as input it is refused.
        if isinstance(value, str) and not value.startswith("ProviderName."):
            # Create a pseudo-member that behaves like an enum member
            pseudo_member = str.__new__(cls, value)
            pseudo_member._name_ = value.upper()
            pseudo_member._value_ = value
            return pseudo_member
        return None  # type: ignore

    @classmethod
    def __get_pydantic_json_schema__(cls, schema, handler):
        """
        Custom JSON schema generation that allows any string value,
        not just the predefined enum values.
        """
        # Get the default schema
        json_schema = handler(schema)

        # Remove the enum constraint to allow any string
        if "enum" in json_schema:
            del json_schema["enum"]

        # Keep the type as string
        json_schema["type"] = "string"

        # Update description to indicate custom providers are allowed
        json_schema["description"] = (
            "Provider name for integrations. "
            "Can be any string value, including custom provider names."
        )

        return json_schema

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type, handler):
        """
        Pydantic v2 core schema that allows any string value.
        """
        from pydantic_core import core_schema

        # Create a string schema that validates any string
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(),
        )


def provider_key(provider: "ProviderName | str") -> str:
    """Normalize a provider to its plain string key.

    Providers reach the registries as either a ``ProviderName`` member or a
    bare string (SDK-registered providers, values loaded from the database).
    ``str(ProviderName.X)`` returns ``"ProviderName.X"`` on Python 3.13, so the
    enum value has to be preferred explicitly — which had been open-coded with
    ``hasattr``/``getattr`` at every call site.
    """
    return getattr(provider, "value", None) or str(provider)


# The services AutoGPT can hold a person's account for. Whether a saved login is such
# a one is inside its encrypted part; its service isn't.
MANAGED_PROVIDERS = frozenset({"agent_mail", "ayrshare"})


def canonical_provider(stored: str) -> str:
    """The canonical provider value for a possibly-legacy stored string.

    On Python 3.13, ``str(ProviderName.MCP)`` returns ``"ProviderName.MCP"``
    instead of ``"mcp"``, and credentials persisted then still carry it.
    Anything already canonical comes back unchanged.
    """
    if not stored.startswith("ProviderName."):
        return stored
    name = stored.removeprefix("ProviderName.")
    try:
        return ProviderName[name].value
    except KeyError:
        # An SDK provider's pseudo-member is named after its value, upper-cased.
        return name.lower()
