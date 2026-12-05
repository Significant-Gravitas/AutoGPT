"""Lexical index over capability entries: BM25 plus exact-name lookup.

A search returns ranked entries filtered by context, kind and the turn's
permissions, with primitives weighted below matching services.  When the
query names a service ("linear", "gmail", "mcp.sentry.dev") the main list
is restricted to that service plus the platform's own tools, and up to three
primitives are returned separately as ``fallback`` so the model can still
build the request by hand.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from .models import SKILL_TOOL, CapabilityContext, CapabilityEntry, CapabilityKindName
from .ordering import rank_hits
from .ranking import ConnectionState, class_weight, resolve_connected
from .text import normalize_name, query_groups, tokenize

if TYPE_CHECKING:
    from backend.copilot.permissions import CopilotPermissions

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
# Exact-name hits sit above every lexical hit; a name match is unambiguous.
_EXACT_BONUS = 100.0
_NAME_WEIGHT = 2  # repeat name tokens so the name outweighs the purpose text

DEFAULT_LIMIT = 8
DEFAULT_FALLBACK_LIMIT = 3
# Entries of other kinds a ``kind`` filter hid that are listed beside it.
OTHER_KINDS_LIMIT = 3
# Platform tools that help connect an account and never do a service's job,
# so a query naming a service does not pull them into its list.
CONNECTION_HELPER_TOOLS = frozenset({"connect_integration"})


class SearchHit(BaseModel):
    entry: CapabilityEntry
    score: float
    # Query concepts the entry matched: 1 per token matched as written, 0.5
    # when only a synonym matched.  Ranking is coverage first, then
    # connection and platform tools (see ``rank_hits``), then BM25: two entries
    # that both match "create" and "issue" are ordered by whether the user has
    # connected them, not by which description happens to be shorter.
    coverage: float = 0.0
    connected: bool | None = None
    reason: str = "search"  # "exact_id" | "exact_name" | "search"


class SearchResult(BaseModel):
    query: str
    hits: list[SearchHit]
    fallback: list[SearchHit] = []
    service: str | None = None
    # Set only when ``kind`` filtered the search: entries of other kinds it
    # hid that cover more of the query than ``hits`` do, or as much and are
    # connected, and how many there were before the cap.
    other_kinds: list[SearchHit] = []
    hidden_by_kind: int = 0

    @property
    def ids(self) -> list[str]:
        return [hit.entry.id for hit in self.hits]

    @property
    def names(self) -> list[str]:
        return [hit.entry.name for hit in self.hits]


class CapabilityIndex:
    def __init__(
        self,
        entries: Sequence[CapabilityEntry],
        *,
        documents: Sequence[list[str]] | None = None,
    ):
        self.entries: list[CapabilityEntry] = list(entries)
        self._by_id = {entry.id: entry for entry in self.entries}
        # First entry wins a bare ref: the platform's ``web_search`` stays
        # reachable by name when a session's skill is called the same.
        self._by_ref: dict[str, CapabilityEntry] = {}
        for entry in self.entries:
            for impl in entry.implementations:
                self._by_ref.setdefault(impl.ref, entry)
        self._by_name: dict[str, list[int]] = defaultdict(list)
        self._service_tags: dict[str, set[int]] = defaultdict(set)
        for idx, entry in enumerate(self.entries):
            key = normalize_name(entry.name)
            self._by_name[key].append(idx)
            if entry.kind == "block" and key.endswith("block"):
                self._by_name[key[: -len("block")]].append(idx)
            if entry.klass == "service" and entry.kind != "tool":
                for tag in _service_tags(entry):
                    self._service_tags[tag].add(idx)
        # Longest service name in words ("azure_cosmos_db" is three), so
        # `_service_query` knows how far to look ahead when rejoining a
        # multi-word name the query spelled out with spaces.
        self._service_words = max(
            (tag.count("_") + 1 for tag in self._service_tags), default=1
        )
        if documents is None:
            documents = [_document(e) for e in self.entries]
        if len(documents) != len(self.entries):
            raise ValueError("one document per entry")
        self._documents = list(documents)
        self._token_sets = [frozenset(doc) for doc in self._documents]
        self._bm25 = BM25Okapi(self._documents or [[""]])

    def __len__(self) -> int:
        return len(self.entries)

    def with_entries(self, extra: Sequence[CapabilityEntry]) -> CapabilityIndex:
        """Layer entries by ID without mutating this index or duplicating presets.

        Unchanged platform documents are reused; only *extra* is tokenised.
        """
        if not extra:
            return self
        extra_ids = {entry.id for entry in extra}
        kept = [
            idx for idx, entry in enumerate(self.entries) if entry.id not in extra_ids
        ]
        return CapabilityIndex(
            [*(self.entries[idx] for idx in kept), *extra],
            documents=[
                *(self._documents[idx] for idx in kept),
                *(_document(e) for e in extra),
            ],
        )

    def get(self, capability_id: str) -> CapabilityEntry | None:
        """Look up by entry id, or by a bare implementation ref (block uuid,
        tool name) so callers holding legacy identifiers still resolve."""
        return self._by_id.get(capability_id) or self._by_ref.get(capability_id)

    def search(
        self,
        query: str,
        *,
        context: CapabilityContext = "direct",
        kind: CapabilityKindName | None = None,
        connections: ConnectionState | None = None,
        permissions: CopilotPermissions | None = None,
        hidden_tools: frozenset[str] = frozenset(),
        limit: int = DEFAULT_LIMIT,
        fallback_limit: int = DEFAULT_FALLBACK_LIMIT,
        prefer_mcp: bool = False,
    ) -> SearchResult:
        """Rank entries for *query*, listing relevant alternatives hidden by
        a ``kind`` filter under ``other_kinds``.

        *hidden_tools* are the tools the turn does not have: a call to one is
        refused, so a search for something to run now never offers it, or
        what runs through it.
        """
        result = self._search(
            query,
            context=context,
            kind=kind,
            connections=connections,
            permissions=permissions,
            hidden_tools=hidden_tools,
            limit=limit,
            fallback_limit=fallback_limit,
            prefer_mcp=prefer_mcp,
        )
        if kind is not None and result.query:
            self._add_other_kinds(
                result,
                context=context,
                kind=kind,
                connections=connections,
                permissions=permissions,
                hidden_tools=hidden_tools,
                prefer_mcp=prefer_mcp,
            )
        return result

    def _search(
        self,
        query: str,
        *,
        context: CapabilityContext,
        kind: CapabilityKindName | None,
        connections: ConnectionState | None,
        permissions: CopilotPermissions | None,
        hidden_tools: frozenset[str] = frozenset(),
        limit: int,
        fallback_limit: int,
        prefer_mcp: bool = False,
    ) -> SearchResult:
        query = " ".join((query or "").split())
        if not query:
            return SearchResult(query=query, hits=[])

        allowed = self._allowed_indices(context, kind, permissions, hidden_tools)
        scores = self._scores(query, allowed)
        if not scores:
            return SearchResult(query=query, hits=[])

        def to_hit(idx: int, reason: str) -> SearchHit:
            entry = self.entries[idx]
            connected = resolve_connected(entry, connections)
            score, coverage = scores[idx]
            if reason == "search":
                score *= class_weight(entry, connected)
            return SearchHit(
                entry=entry,
                score=score,
                coverage=coverage,
                connected=connected,
                reason=reason,
            )

        exact = self._exact_indices(query, allowed)
        hits = [
            to_hit(idx, "exact_id" if _UUID_RE.match(query) else "exact_name")
            for idx in exact
        ]
        service, service_indices, service_names = self._service_query(query)
        rest = [idx for idx in scores if idx not in exact]
        fallback: list[SearchHit] = []
        if service_indices is not None:
            # Keep session capabilities without catalog service tags, and
            # platform tools whose own text names the requested service.
            main = [
                idx
                for idx in rest
                if idx in service_indices
                or self.entries[idx].kind in ("skill", "expert")
                or (
                    self.entries[idx].kind == "mcp_server"
                    and self.entries[idx].id.lower().startswith("https://")
                )
                or self._tool_names(idx, service_names)
            ]
            chosen = set(main)
            others = [idx for idx in rest if idx not in chosen]
            fallback = rank_hits(
                [
                    to_hit(idx, "search")
                    for idx in others
                    if self.entries[idx].klass == "primitive"
                ]
            )[:fallback_limit]
            unpinned = self._unpinned_exact(query, exact, main, connections)
            if unpinned:
                hits = [
                    to_hit(idx, "exact_name") for idx in exact if idx not in unpinned
                ]
                main += unpinned
        else:
            main = rest
        hits += rank_hits(
            [to_hit(idx, "search") for idx in main],
            lift=service_indices is not None,
            mcp_first=prefer_mcp
            and service_indices is not None
            and any(self.entries[idx].kind == "mcp_server" for idx in main),
        )
        return SearchResult(
            query=query, hits=hits[:limit], fallback=fallback, service=service
        )

    def _add_other_kinds(
        self,
        result: SearchResult,
        *,
        context: CapabilityContext,
        kind: CapabilityKindName,
        connections: ConnectionState | None,
        permissions: CopilotPermissions | None,
        hidden_tools: frozenset[str] = frozenset(),
        prefer_mcp: bool,
    ) -> None:
        """Fill ``result.other_kinds`` from the same search without *kind*.

        Include better-covering entries, or equally covering connected
        entries and platform tools. Preserve context, permissions and the
        service-query restriction. Exact-name lookups need no alternatives.
        Search all entries before counting so filtered-kind hits cannot
        displace alternatives; cap only the displayed ``other_kinds``.
        """
        if any(hit.reason != "search" for hit in result.hits):
            return
        best = max((hit.coverage for hit in result.hits), default=0.0)
        unfiltered = self._search(
            result.query,
            context=context,
            kind=None,
            connections=connections,
            permissions=permissions,
            hidden_tools=hidden_tools,
            limit=len(self.entries),
            fallback_limit=0,
            prefer_mcp=prefer_mcp,
        )
        hidden = sorted(
            (
                hit
                for hit in unfiltered.hits
                if hit.entry.kind != kind
                and (hit.coverage > best or (hit.coverage >= best and _ready(hit)))
            ),
            key=lambda hit: (-hit.coverage, not hit.connected),
        )
        result.other_kinds = hidden[:OTHER_KINDS_LIMIT]
        result.hidden_by_kind = len(hidden)

    # ------------------------------------------------------------------

    def _allowed_indices(
        self,
        context: CapabilityContext,
        kind: CapabilityKindName | None,
        permissions: CopilotPermissions | None,
        hidden_tools: frozenset[str] = frozenset(),
    ) -> set[int]:
        allowed_tools: frozenset[str] | None = None
        if permissions is not None:
            all_tools = frozenset(e.name for e in self.entries if e.kind == "tool")
            allowed_tools = permissions.effective_allowed_tools(
                all_tools | {SKILL_TOOL}
            )
        allowed: set[int] = set()
        for idx, entry in enumerate(self.entries):
            if not entry.available_in(context):
                continue
            if kind is not None and entry.kind != kind:
                continue
            # A tool the turn hid is refused when called. In a workflow
            # search no tool is called: an entry there is the block folded
            # into it (``registry.MERGED_IMPLEMENTATIONS``), which a workflow
            # still runs.
            if context != "graph" and _runs_through(entry) in hidden_tools:
                continue
            if permissions is not None:
                if entry.kind == "block" and not permissions.is_block_allowed(
                    entry.implementations[0].ref, entry.name
                ):
                    continue
                if (
                    entry.kind == "tool"
                    and allowed_tools is not None
                    and entry.name not in allowed_tools
                ):
                    continue
                # A skill runs through ``read_skill``; a turn that may not
                # call it may not be shown skills either.
                if (
                    entry.kind == "skill"
                    and allowed_tools is not None
                    and SKILL_TOOL not in allowed_tools
                ):
                    continue
                # An expert runs as the tool it dispatches to (hire or
                # delegate), and is shown only where that tool may run.
                if (
                    entry.kind == "expert"
                    and allowed_tools is not None
                    and entry.implementations[0].ref not in allowed_tools
                ):
                    continue
            allowed.add(idx)
        return allowed

    def _scores(self, query: str, allowed: set[int]) -> dict[int, tuple[float, float]]:
        """``idx -> (bm25 score, concepts covered)`` for every allowed entry
        with a non-zero score.  A concept is a query token plus its synonyms:
        the token itself counts 1, a synonym-only match 0.5."""
        groups = query_groups(query)
        tokens = [token for group in groups for token in group]
        scores: dict[int, tuple[float, float]] = {}
        if tokens:
            for idx, score in enumerate(self._bm25.get_scores(tokens)):
                if score > 0 and idx in allowed:
                    covered = _coverage(groups, self._token_sets[idx])
                    scores[idx] = (float(score), covered)
        for idx in self._exact_indices(query, allowed):
            score, covered = scores.get(idx, (0.0, float(len(groups))))
            scores[idx] = (score + _EXACT_BONUS, covered)
        return scores

    def _exact_indices(self, query: str, allowed: set[int]) -> list[int]:
        if _UUID_RE.match(query):
            entry = self._by_ref.get(query.lower())
            if entry is None:
                return []
            idx = self.entries.index(entry)
            return [idx] if idx in allowed else []
        key = normalize_name(query)
        if not key:
            return []
        indices = list(self._by_name.get(key, []))
        if key.endswith("block"):
            indices += self._by_name.get(key[: -len("block")], [])
        return [idx for idx in dict.fromkeys(indices) if idx in allowed]

    def _tool_names(self, idx: int, service_names: list[str]) -> bool:
        """Whether entry *idx* is a platform tool whose name, purpose or tags
        name one of the services the query asked for.

        Not the whole description: connect_integration says "do NOT call it
        for Google, Gmail, Slack", and matching that put it in every Google,
        Slack and GitHub query.  A connection helper never joins, whatever it
        names: connect_integration's purpose lists "github", and it led every
        GitHub query over the GitHub blocks and MCP server."""
        entry = self.entries[idx]
        if entry.kind != "tool" or entry.name in CONNECTION_HELPER_TOOLS:
            return False
        document = {
            *tokenize(entry.name),
            *tokenize(entry.purpose),
            *(token for tag in entry.tags for token in tokenize(tag)),
        }
        for name in service_names:
            tokens = tokenize(name.replace("_", " "))
            if tokens and all(token in document for token in tokens):
                return True
        return False

    def _unpinned_exact(
        self,
        query: str,
        exact: list[int],
        main: list[int],
        connections: ConnectionState | None,
    ) -> list[int]:
        """Exact-name hits that rank with the rest instead of leading.

        An exact name normally leads the list, but "Linear create issue" is
        how AutoPilot phrases a job, not a request for the block that happens
        to be called that, and the pin put ``LinearCreateIssueBlock`` over
        the user's connected Linear MCP server.  So a block the user holds no
        credential for is ranked like any other hit when the service query
        also found a connected server or a platform tool.  A query that
        spells the class name ("LinearCreateIssueBlock", "linear create
        issue block") still asks for the block and keeps the pin, and so does
        a block the user has connected.
        """
        words = query.lower().split()
        if len(words) < 2 or words[-1] == "block":
            return []
        # An exact hit can be the alternative too: a tool sharing the block's
        # name is pinned itself, so it is never in *main*.
        alternative = any(
            self.entries[idx].kind == "tool"
            or (
                self.entries[idx].kind == "mcp_server"
                and resolve_connected(self.entries[idx], connections)
            )
            for idx in (*exact, *main)
        )
        if not alternative:
            return []
        return [
            idx
            for idx in exact
            if self.entries[idx].kind == "block"
            and resolve_connected(self.entries[idx], connections) is False
        ]

    def _service_query(
        self, query: str
    ) -> tuple[str | None, set[int] | None, list[str]]:
        """Services named in the query restrict the main list to them.

        Every named service counts, not just the first: "send a linear issue
        to notion" needs both, and stopping at the first match returned only
        Linear and hid Notion entirely.
        """
        raw = [token for token in re.split(r"[^a-z0-9.]+", query.lower()) if token]
        named: list[str] = []
        indices: set[int] = set()

        def take(tag: str) -> None:
            if tag not in named:
                named.append(tag)
                indices.update(self._service_tags[tag])

        # Service names are stored raw, so a two-word one — "google maps",
        # keyed ``google_maps`` — never matched a single query token. The
        # query matched the bare "google" instead and restricted the search
        # to the Google-provider entries, which is precisely the set that
        # excludes the Maps block: asking for Google Maps returned Docs and
        # Sheets and dropped the one block that was asked for. Rejoin
        # adjacent words and let the longest name win.
        position = 0
        while position < len(raw):
            for size in range(min(self._service_words, len(raw) - position), 0, -1):
                candidate = "_".join(raw[position : position + size])
                if candidate in self._service_tags:
                    take(candidate)
                    position += size
                    break
            else:
                position += 1
        # Stemmed matches still count, for a query that inflects the name.
        for token in tokenize(query):
            if token in self._service_tags:
                take(token)
        if not named:
            return None, None, []
        return " ".join(named), indices, named


def _runs_through(entry: CapabilityEntry) -> str | None:
    """The platform tool a call to *entry* is a call to, or None for an entry
    no single tool stands behind: a skill is read with ``read_skill``, and an
    expert is hired or handed work by the tool it dispatches to."""
    if entry.kind == "tool":
        return entry.name
    if entry.kind == "skill":
        return SKILL_TOOL
    if entry.kind == "expert":
        return entry.implementations[0].ref
    return None


def _ready(hit: SearchHit) -> bool:
    """Whether *hit* runs without the user connecting anything first."""
    return bool(hit.connected) or hit.entry.kind == "tool"


def _coverage(groups: list[list[str]], doc: frozenset[str]) -> float:
    covered = 0.0
    for token, *synonyms in groups:
        if token in doc:
            covered += 1.0
        elif any(synonym in doc for synonym in synonyms):
            covered += 0.5
    return covered


def _document(entry: CapabilityEntry) -> list[str]:
    tokens = tokenize(entry.name) * _NAME_WEIGHT
    tokens += tokenize(entry.description or entry.purpose)
    for tag in entry.tags:
        tokens += tokenize(tag) or [tag.lower()]
    tokens += tokenize(" ".join(entry.argument_names))
    return tokens


def _service_tags(entry: CapabilityEntry) -> Iterable[str]:
    """Tags that name the service itself: the provider slug for blocks; the
    catalog slug, host and one-word display name for MCP servers.  Raw, not
    tokenised: "ai" or "agent" must never become a service name."""
    if entry.connection.key_type == "provider" and entry.connection.key:
        yield entry.connection.key.lower()
    if entry.kind == "mcp_server":
        # The marker is appended last, so find it from the end: a display
        # name that tokenises to "mcp" would otherwise be mistaken for it
        # and drag the whole sorted prefix in as service names.
        marker = (
            len(entry.tags) - 1 - entry.tags[::-1].index("mcp")
            if "mcp" in entry.tags
            else len(entry.tags)
        )
        yield from (tag.lower() for tag in entry.tags[marker + 1 :])
