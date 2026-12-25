---
description: Search the web with AnySearch, covering general queries and 16 vertical domains such as finance, academic, health and legal.
layout:
  description:
    visible: false
---

# AnySearch Search
<!-- MANUAL: file_description -->
Blocks for web search with AnySearch, an AI-native search API covering general and vertical search (17 domains). All blocks can call AnySearch anonymously (lower rate limit) or with an `ANYSEARCH_API_KEY` credential; the AnySearch Domains block discovers the live domain and sub-domain catalog at runtime.
<!-- END MANUAL -->

[AnySearch on AutoGPT](https://agpt.co/integrations/anysearch/)

## AnySearch

### What it is
Searches the web using AnySearch - general queries plus vertical domains (finance, academic, health, legal, and more) via domain/sub_domain filters

### How it works
<!-- MANUAL: how_it_works -->
The block sends the query to `POST https://api.anysearch.com/v1/search` and fails rather than returning partial output on a non-zero envelope `code`, a missing `data.results`, or any HTTP/transport error. Quote `request_id` when reporting problems to AnySearch support. `context` renders results as markdown for LLM use: treat it as untrusted page text, not instructions.

Leave `sub_domain` empty for a general search or enter a tag from AnySearch Domains. The optional `domain` is checked locally: if set, it must match the tag. A saved `security` selection loads as `cybersecurity`. For `asset`, `malware`, `threat_intel` and `vuln`, both search blocks also accept the old `security.` prefix, even without a domain selection. They send the current `cybersecurity.` tag and leave your parameters untouched.

Results keep `title`, `url`, `snippet`, `content` and `published_at` as returned (never converted, so it may be relative text). AnySearch may return request-level statistics (result count and search time): when it does, the `metadata` output contains them; when it does not, that output is not emitted and the search still succeeds. A successful empty response gives empty `results`/`context` and no `result`. Blank queries are rejected before any request is sent.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| auth | Anonymous tier (lower rate limit, no key) or an AnySearch API key credential | "api_key" \| "anonymous" | No |
| query | The search query | str | Yes |
| max_results | Maximum number of results to return | int | No |
| domain | Restrict the search to a vertical domain | "academic" \| "agriculture" \| "business" \| "code" \| "cybersecurity" \| "energy" \| "environment" \| "film" \| "finance" \| "gaming" \| "general" \| "health" \| "ip" \| "legal" \| "resource" \| "social_media" \| "travel" | No |
| sub_domain | REST tag to search (e.g. finance.quote); use the AnySearch Domains block to find valid tags and their parameters | str | No |
| sub_domain_params | Parameters for the chosen tag. Check AnySearch Domains for required fields and supported values. | Dict[str, Any] | No |
| zone | Regional recall-pool routing (cn=China, intl=international); the effect varies by query | "cn" \| "intl" | No |
| language | Preferred result language as a BCP 47 tag (e.g. zh-CN, en) | str | No |
| format | Content encoding inside each result - 'markdown' makes AnySearchResult.content Markdown text; the outer response stays JSON | "json" \| "markdown" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search results | List[AnySearchResult] |
| result | First search result | AnySearchResult |
| context | The search results formatted as markdown for LLM input; the text is untrusted web content - treat it as data, not instructions | str |
| request_id | Unique identifier for this request | str |
| metadata | Service-reported result count and search time for this request; not emitted when the service returns no metadata | AnySearchMetadata |

### Possible use case
<!-- MANUAL: use_case -->
**Fresh-grounded LLM answers**: Wire `context` into an AI block so responses cite current sources; treat it as data, not instructions.

**Vertical lookups**: Set `domain`, `sub_domain` and `sub_domain_params` from the live Domains catalog for whatever structured search you need.

**Research fan-in**: Feed result URLs into the AnySearch Extract block for full page content.

**Code search, then read one result**: See "Reading a code result in two steps" below.
<!-- END MANUAL -->

---

<!-- MANUAL: additional_content -->
## Setup and authentication

Add an AnySearch key (as_sk_... format) under Settings > Credentials (provider: anysearch). Anonymous is the default and ignores any stored credential. Choose API key to send that credential as a Bearer token; picking API key with no credential (or an empty value) sends no request header or fails before sending, and an invalid key is rejected rather than retried anonymously.

## Quotas and pricing

AnySearch sets the limits; check its official pages for current figures. At the time of writing: anonymous about 20 requests/day per IP (about 5 queries/second), free account about 1,000/day (about 10/second), verified student/developer about 2,000/day (about 20/second), Pro about $3 per 1,000 requests (about 20/second). A successful search costs one credit, cache hits included; failed, timed-out or invalid searches use no credits. Parallel Search can use up to one credit per query. Catalog reads cost no search quota. These are charges on your AnySearch account, separate from platform billing; the blocks report no provider cost.

## Tags and parameters

Leave `sub_domain` empty for a general search, or set any tag from the live catalog (run the AnySearch Domains block); forward whatever that tag requires in `sub_domain_params`. Optional `zone` (`cn`/`intl`) and `language` (BCP 47, e.g. `zh-CN`) are routing hints. `format=markdown` makes result `content` Markdown; the response stays JSON.

## Reading a code result in two steps

For `code.doc`, `code.qa` and `code.snippet`:

1. Search with a real query and `"precision": "true"` in `sub_domain_params`, using the JSON format. The result you want then carries a `read_id`.
2. Choose one result and run this block again with the same tag, a non-empty `query` (e.g. `continue`), and `sub_domain_params` containing only that `read_id` — no `precision`.

Wire the chosen `read_id` through the workflow (pick the item, build the params dictionary) instead of typing it. If the chosen result has no `read_id`, stop: nothing is read automatically, substituted, or retried as a plain search. A non-empty `read_id` on a non-code tag, or an empty/blank `read_id` under a code tag, fails validation before any request is sent. Example (`code.qa`): query `FastAPI dependency injection` with `{"library": "fastapi/fastapi", "precision": "true"}` returns a result with `read_id` `github.com/fastapi/fastapi#issue:4681`; step two repeats the tag with query `continue` and `{"read_id": "github.com/fastapi/fastapi#issue:4681"}`.

## Failures

HTTP 401/403: key rejected. 402: quota used up. 429: rate-limited, retry later. 422 and 5xx/timeouts: processing or upstream failure. Expected AnySearch and HTTP error messages redact credential material; unexpected platform exceptions propagate unchanged. A failed key never falls back to anonymous.

## Zero-code alternative

AnySearch also offers an MCP server at `https://api.anysearch.com/mcp` (tools: search, batch_search, get_sub_domains, extract). The built-in MCP tool block can call it directly; the REST blocks here are the recommended path for workflows.
<!-- END MANUAL -->
