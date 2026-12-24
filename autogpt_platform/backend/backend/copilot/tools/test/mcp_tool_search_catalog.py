from typing import Any

# Higgsfield's largest name families, measured on 2026-12-18.
FAMILIES = ("scene", "get", "gpu", "ads", "show", "list", "editing", "tiktok")
FAMILIES += ("canvas", "generate", "elements", "create", "marketing", "workspace")
FAMILIES += ("ai", "update", "publish", "media", "website", "meta")
NOUNS = ("assets", "folders", "presets", "jobs", "styles", "templates", "comments")
NOUNS += ("campaigns", "voices", "clips", "frames", "rooms", "models", "credits")
# Higgsfield's largest schema is 42 KB and its longest description 7 KB.
LARGE_SCHEMA_TOOL = "scene_frames"
LONG_DESCRIPTION_TOOL = "get_presets"
_FILLER = "Each comes back with its id, name and status. "
# Sentences of filler per description: a short list for sweeping every tool,
# and one about as large as Higgsfield's 662 KB.
SHORT_DESCRIPTIONS = 2
HIGGSFIELD_DESCRIPTIONS = 45


def catalog(fillers: int = SHORT_DESCRIPTIONS) -> list[dict[str, Any]]:
    names = [f"{family}_{noun}" for family in FAMILIES for noun in NOUNS][:274]
    names.insert(110, "list_projects")
    return [_catalog_tool(name, index, fillers) for index, name in enumerate(names)]


# Words only the description, and only the argument names, of a listed tool
# hold.
def description_word(index: int) -> str:
    return f"dw{index:04d}"


def argument_word(index: int) -> str:
    return f"aw{index:04d}"


# Named for reading, so a run needs no review; each description holds its own
# word.
def numbered_tools(count: int, name_length: int = 0) -> list[dict[str, Any]]:
    return [
        tool(
            (
                f"get_item_{index:04d}_".ljust(name_length, "x")
                if name_length
                else f"get_item_{index:04d}"
            ),
            f"Item {description_word(index)}.",
            {"type": "object", "properties": {"id": {"type": "string"}}},
        )
        for index in range(count)
    ]


def shared_words_tools() -> list[dict[str, Any]]:
    return [
        tool(name, "Reads a project in the Acme workspace.")
        for name in ("get_alpha", "get_beta", "get_gamma", "get_delta")
    ]


def tool(name: str, description: str, schema: dict | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": schema
        or {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["workspace_id"],
        },
    }


def _catalog_tool(name: str, index: int, fillers: int) -> dict[str, Any]:
    description = (
        f"{name.replace('_', ' ').capitalize()} for the account, filed under "
        f"{description_word(index)}. "
    )
    description += _FILLER * (160 if name == LONG_DESCRIPTION_TOOL else fillers)
    properties: dict[str, Any] = {
        "workspace_id": {"type": "string"},
        f"filter_{argument_word(index)}": {"type": "string"},
    }
    if name == LARGE_SCHEMA_TOOL:
        setting = {"type": "string", "description": "One setting. " * 9}
        properties["operations"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {f"setting_{n}": setting for n in range(247)},
            },
        }
    return tool(
        name,
        description,
        {"type": "object", "properties": properties, "required": ["workspace_id"]},
    )
