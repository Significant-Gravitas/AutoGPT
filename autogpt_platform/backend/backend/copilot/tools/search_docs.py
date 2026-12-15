"""SearchDocsTool - Search documentation using hybrid search."""

import logging
from typing import Any

from prisma.enums import ContentType

from backend.api.features.search.hybrid_search import (
    MAX_SEARCH_QUERY_LENGTH,
    HybridSearchRow,
    bound_search_query,
)
from backend.copilot.model import ChatSession
from backend.data.db_accessors import search
from backend.util.docs import make_doc_url

from .base import BaseTool
from .external_scope import error_detail
from .models import (
    DocSearchResult,
    DocSearchResultsResponse,
    ErrorResponse,
    NoResultsResponse,
    ToolResponseBase,
)

logger = logging.getLogger(__name__)

# Maximum number of results to return
MAX_RESULTS = 5

# Snippet length for preview
SNIPPET_LENGTH = 200


class SearchDocsTool(BaseTool):
    """Tool for searching AutoGPT platform documentation."""

    @property
    def name(self) -> str:
        return "search_docs"

    @property
    def allow_external_use(self):
        return True, []

    @property
    def description(self) -> str:
        return "Search platform documentation by keyword. Use tool:get_doc_page to read full results."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Documentation search query.",
                },
            },
            "required": ["query"],
        }

    @property
    def requires_auth(self) -> bool:
        return False  # Documentation is public

    def _create_snippet(self, content: str, max_length: int = SNIPPET_LENGTH) -> str:
        """Create a short snippet from content for preview."""
        # Remove markdown formatting for cleaner snippet
        clean_content = content.replace("#", "").replace("*", "").replace("`", "")
        # Remove extra whitespace
        clean_content = " ".join(clean_content.split())

        if len(clean_content) <= max_length:
            return clean_content

        # Truncate at word boundary
        truncated = clean_content[:max_length]
        last_space = truncated.rfind(" ")
        if last_space > max_length // 2:
            truncated = truncated[:last_space]

        return truncated + "..."

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        query: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        """Search documentation and return relevant sections.

        Args:
            user_id: User ID (not required for docs)
            session: Chat session
            query: Search query

        Returns:
            DocSearchResultsResponse: List of matching documentation sections
            NoResultsResponse: No results found
            ErrorResponse: Error message
        """
        original_length = len(query.strip())
        query = bound_search_query(query, user_id=user_id)
        session_id = session.session_id if session else None
        # Said in the answer, so the model does not report a result as covering
        # words that never reached the index.
        cut_notice = (
            f" Only the first {MAX_SEARCH_QUERY_LENGTH} characters of the query"
            " were searched."
            if original_length > MAX_SEARCH_QUERY_LENGTH
            else ""
        )

        if not query:
            return ErrorResponse(
                message="Please provide a search query.",
                error="Missing query parameter",
                session_id=session_id,
            )

        try:
            # Search using hybrid search for DOCUMENTATION content type only
            results, total = await search().unified_hybrid_search(
                query=query,
                content_types=[ContentType.DOCUMENTATION],
                page=1,
                page_size=MAX_RESULTS * 2,  # Fetch extra for deduplication
                min_score=0.1,  # Lower threshold for docs
            )

            if not results:
                return NoResultsResponse(
                    message=f"No documentation found for '{query}'." + cut_notice,
                    suggestions=[
                        "Try different keywords",
                        "Use more general terms",
                        "Check for typos in your query",
                    ],
                    session_id=session_id,
                )

            # Deduplicate by document path (keep highest scoring section per doc)
            seen_docs: dict[str, HybridSearchRow] = {}
            for result in results:
                metadata = result.get("metadata", {})
                doc_path = metadata.get("path", "")

                if not doc_path:
                    continue

                # Keep the highest scoring result for each document
                if doc_path not in seen_docs:
                    seen_docs[doc_path] = result
                elif result.get("combined_score", 0) > seen_docs[doc_path].get(
                    "combined_score", 0
                ):
                    seen_docs[doc_path] = result

            # Sort by score and take top MAX_RESULTS
            deduplicated = sorted(
                seen_docs.values(),
                key=lambda x: x.get("combined_score", 0),
                reverse=True,
            )[:MAX_RESULTS]

            if not deduplicated:
                return NoResultsResponse(
                    message=f"No documentation found for '{query}'." + cut_notice,
                    suggestions=[
                        "Try different keywords",
                        "Use more general terms",
                    ],
                    session_id=session_id,
                )

            # Build response
            doc_results: list[DocSearchResult] = []
            for result in deduplicated:
                metadata = result.get("metadata", {})
                doc_path = metadata.get("path", "")
                doc_title = metadata.get("doc_title", "")
                section_title = metadata.get("section_title", "")
                searchable_text = result.get("searchable_text", "")
                score = result.get("combined_score", 0)

                doc_results.append(
                    DocSearchResult(
                        title=doc_title or section_title or doc_path,
                        path=doc_path,
                        section=section_title,
                        snippet=self._create_snippet(searchable_text),
                        score=round(score, 3),
                        doc_url=make_doc_url(doc_path),
                    )
                )

            return DocSearchResultsResponse(
                message=f"Found {len(doc_results)} relevant documentation"
                f" sections.{cut_notice}",
                results=doc_results,
                count=len(doc_results),
                query=query,
                session_id=session_id,
            )

        except Exception as e:
            logger.error(f"Documentation search failed: {e}")
            return ErrorResponse(
                message=f"Failed to search documentation: {error_detail(e, session)}",
                error="search_failed",
                session_id=session_id,
            )
