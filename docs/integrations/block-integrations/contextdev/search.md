---
description: Search the web with Context.dev using either keyless anonymous access (up to 10 results) or a `CONTEXTDEV_API_KEY` credential (up to 100 results) with optional domain filtering.
layout:
  description:
    visible: false
---

# Context.dev Search
<!-- MANUAL: file_description -->
Search the web with Context.dev using either keyless anonymous access (up to 10 results) or a `CONTEXTDEV_API_KEY` credential (up to 100 results) with optional domain filtering.
<!-- END MANUAL -->

[Context.dev on AutoGPT](https://agpt.co/integrations/contextdev/)

## Context Dev Search

### What it is
Search the web using Context.dev (works keyless or with an API key).

### How it works
<!-- MANUAL: how_it_works -->
Sends a `POST https://api.context.dev/v1/search` request with the trimmed query (up to 500 characters), result limit, and optional `includeDomains` / `excludeDomains` filters. Anonymous mode omits the `Authorization` header (capped at 10 results); API Key mode sends a Bearer token and supports up to 100 results. Results are sanitized and emitted as `results`, per-item `result`, a formatted `context` string, and `request_id`.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| auth | Authentication mode. Anonymous works with no API key (up to 10 results); API Key unlocks up to 100 results and higher limits. | "anonymous" \| "api_key" | No |
| query | Search query (up to 500 characters). | str | Yes |
| max_results | Maximum number of results to return (1-10 anonymous, 1-100 with API key). | int | No |
| include_domains | Optional list of domains to include in search results. | List[str] | No |
| exclude_domains | Optional list of domains to exclude from search results. | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search result objects from Context.dev. | List[Dict[str, Any]] |
| result | Each search result emitted individually. | Dict[str, Any] |
| context | Formatted text summary of all search results. | str |
| request_id | Context.dev request ID for debugging. | str |

### Possible use case
<!-- MANUAL: use_case -->
Run live web research in an agent workflow without requiring an API key up front, or filter searches to trusted documentation domains before passing the `context` output to an LLM.
<!-- END MANUAL -->

---
