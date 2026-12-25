---
description: Run up to five AnySearch web searches in one block, anonymously or with an AnySearch API key.
layout:
  description:
    visible: false
---

# AnySearch Parallel Search
<!-- MANUAL: file_description -->
Runs multiple AnySearch queries in a single block (client-side concurrency, max 5 queries). Runs anonymously or with an `ANYSEARCH_API_KEY` credential - see the AnySearch Search page for setup.
<!-- END MANUAL -->

[AnySearch on AutoGPT](https://agpt.co/integrations/anysearch/)

## AnySearch Parallel Search

### What it is
Runs several AnySearch queries in parallel (client-side concurrency via asyncio)

### How it works
<!-- MANUAL: how_it_works -->
Each query is its own `POST /v1/search`, so five successful queries can cost five credits; failed, timed-out or invalid queries use none (see the Search page for auth, quotas and pricing). Results come back grouped per query, in input order; each group has its own error, `request_id`, and `metadata` when AnySearch returns it. A failed query fills only its own group's error — expected errors don't stop the others, but an unexpected exception fails the whole block and cancels the rest.

Shared inputs (tag, params, `zone`, `language`, `format`, `max_results`) apply to every query. Leave `sub_domain` empty for a general search, or give any live-catalog tag without `domain`; when `domain` is set it must match the tag's prefix. Blank queries are rejected individually in place (valid ones still run; all-blank sends nothing), while shared-input mistakes stop the batch before anything is sent.

For a two-step code read, run the code tag here with `"precision": "true"` and the JSON format, then select one query group, then one result inside it, and pass that result's `read_id` to a single Search block (same tag, non-empty query, only `read_id` in params). One shared non-empty `read_id` cannot be fanned out to several queries — it fails validation before requests are sent; an empty/blank `read_id` under a code tag is also rejected. Nothing is read automatically.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| auth | Anonymous tier (lower rate limit, no key) or an AnySearch API key credential | "api_key" \| "anonymous" | No |
| queries | The search queries to run in parallel (max 5) | List[str] | Yes |
| max_results | Maximum number of results per query | int | No |
| domain | Restrict every query to a vertical domain | "academic" \| "agriculture" \| "business" \| "code" \| "cybersecurity" \| "energy" \| "environment" \| "film" \| "finance" \| "gaming" \| "general" \| "health" \| "ip" \| "legal" \| "resource" \| "social_media" \| "travel" | No |
| sub_domain | REST tag to search, applied to every query (e.g. finance.quote); use the AnySearch Domains block to find valid tags and their parameters | str | No |
| sub_domain_params | Structured parameters for the shared tag, sent as REST params to every query; find required parameters via the AnySearch Domains block | Dict[str, Any] | No |
| zone | Regional recall-pool routing (cn=China, intl=international) applied to every query; the effect varies by query | "cn" \| "intl" | No |
| language | Preferred result language as a BCP 47 tag (e.g. zh-CN, en), applied to every query | str | No |
| format | Content encoding inside each result - 'markdown' makes AnySearchResult.content Markdown text; the outer response stays JSON | "json" \| "markdown" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | One result group per query, in input order | List[AnySearchQueryResults] |

### Possible use case
<!-- MANUAL: use_case -->
**Multi-angle research**: Fan out 2-5 phrasings of one question, then merge the groups for synthesis.

**Shared-vertical sweep**: Run several phrasings under one shared tag and params from the live catalog.

**Code search, then read one result**: Select one group, then one item, and feed its `read_id` into a single Search block (see How it works).
<!-- END MANUAL -->

---
