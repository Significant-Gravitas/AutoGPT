"""Ranks one MCP server's tools against a query, the way the capability index
ranks its entries: BM25 over each tool's name, description and argument
names, query concepts covered first, an exact name above every other hit.
Pure, so callers run it off the event loop."""

from collections.abc import Sequence

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from backend.blocks.mcp.client import MCPTool

from .text import normalize_name, query_groups, tokenize

_NAME_WEIGHT = 3
# Of a description, and of the joined argument names.
_TEXT_MAX_CHARS = 2000


class ToolMatches(BaseModel):
    hits: list[MCPTool]
    matched: int


def rank_tools(tools: Sequence[MCPTool], query: str, limit: int) -> ToolMatches:
    """The *limit* best tools for *query*, best first, and how many matched:
    an exact name first, then by concepts covered, then score, then the
    server's own order. A tool matches when its name is the query or its
    text holds a query concept."""
    candidates = list(tools)
    groups = query_groups(query)
    documents = [_document(tool) for tool in candidates]
    scores = _bm25_scores(documents, [token for group in groups for token in group])
    key = normalize_name(query)
    ranked: list[tuple[bool, float, float, int]] = []
    for position, (tool, document, score) in enumerate(
        zip(candidates, documents, scores)
    ):
        exact = bool(key) and normalize_name(tool.name) == key
        covered = len(groups) if exact else _coverage(groups, set(document))
        if not exact and covered <= 0:
            continue
        ranked.append((exact, covered, max(score, 0.0), position))
    ranked.sort(key=lambda hit: (not hit[0], -hit[1], -hit[2], hit[3]))
    return ToolMatches(
        hits=[candidates[position] for *_, position in ranked[:limit]],
        matched=len(ranked),
    )


def _document(tool: MCPTool) -> list[str]:
    properties = tool.input_schema.get("properties")
    arguments = " ".join(properties) if isinstance(properties, dict) else ""
    return (
        tokenize(tool.name) * _NAME_WEIGHT
        + tokenize(tool.description[:_TEXT_MAX_CHARS])
        + tokenize(arguments[:_TEXT_MAX_CHARS])
    )


def _bm25_scores(documents: list[list[str]], tokens: list[str]) -> list[float]:
    # BM25Okapi divides by the vocabulary's size, which is zero when no
    # document has a token.
    if not tokens or not any(documents):
        return [0.0] * len(documents)
    return [float(score) for score in BM25Okapi(documents).get_scores(tokens)]


def _coverage(groups: list[list[str]], document: set[str]) -> float:
    """1 per query concept the document holds as written, 0.5 when only a
    synonym of it is there."""
    covered = 0.0
    for token, *synonyms in groups:
        if token in document:
            covered += 1.0
        elif any(synonym in document for synonym in synonyms):
            covered += 0.5
    return covered
