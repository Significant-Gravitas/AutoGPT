"""What there is to tell of a block that acts outside the platform, and of a tool on an
outside server. A workflow's steps are in ``outward_steps``, a browser's page in
``browser_subject``."""

from typing import Any

from backend.blocks._base import Block, BlockEffect
from backend.integrations.mcp_catalog import MCPToolEffect

from .arms.table import Tier
from .effects import SQL_QUERY, WEB_REQUESTS, http_method
from .told import Told, quoted

# The least an outward block does, by its own declaration.
LEAST_DECLARED: dict[BlockEffect | None, Tier] = {
    BlockEffect.EXTERNAL: "consequential",
    BlockEffect.EXTERNAL_JUDGED: "own_recoverable",
}
# The least that a query does which may write, and a web request that isn't a GET: a
# question to an AI service is a POST as much as an order is.
LEAST_OF_SQL: Tier = "own_recoverable"
LEAST_OF_A_REQUEST: Tier = "own_recoverable"
_NAME_CHARS = 200
_UNMAPPED = "Nobody has checked what this tool does."
_CHECKED: dict[MCPToolEffect | None, str] = {
    "external": (
        "The platform's own check of this server says the tool changes something in the "
        "outside service."
    ),
    "irreversible": (
        "The platform's own check of this server says what the tool does cannot be "
        "undone."
    ),
    None: f"{_UNMAPPED} Its name is the server's own word for it.",
}


def told_of_block(
    block: Block, inputs: dict[str, Any], effect: BlockEffect | None
) -> Told | None:
    """None where it does nothing outside, or nobody can say what it does."""
    if effect not in LEAST_DECLARED:
        return None
    name = type(block).__name__
    if name in WEB_REQUESTS:
        fact = (
            f"It runs {name}: one HTTP request, sent exactly as the arguments say. The "
            f"platform has read only its method, {http_method(inputs)}."
        )
        return Told(kind="web_request", facts=(fact,), least=LEAST_OF_A_REQUEST)
    if name == SQL_QUERY:
        fact = (
            f"It runs {name} on a database the user connected, with read_only off: the "
            "query in the arguments may change or delete data."
        )
        return Told(kind="sql", facts=(fact,), least=LEAST_OF_SQL)
    # The judge reads what it declares in a block of its own (``arms/facts.py``).
    return Told(kind="block", least=LEAST_DECLARED[effect])


def told_of_tool(
    tool: str, host: str, address: str, mapped: MCPToolEffect | None
) -> Told | None:
    """``mapped``: what somebody checked of it, in ``mcp_effects.json``."""
    if mapped == "read":
        return None
    fact = (
        f"It calls the tool {quoted(tool, _NAME_CHARS)} on the server {host}, at "
        f"{quoted(address, _NAME_CHARS)}."
    )
    return Told(
        kind="mcp",
        facts=(fact, _CHECKED[mapped]),
        on_card=(_UNMAPPED,) if mapped is None else (),
        least="consequential" if mapped == "irreversible" else "own_recoverable",
    )
