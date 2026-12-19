---
description: Web search with the Perplexity Search API, which returns ranked results with titles, URLs and query-relevant snippets.
layout:
  description:
    visible: false
---

# Perplexity Search API
<!-- MANUAL: file_description -->
Web search with the Perplexity Search API, which returns ranked results with titles, URLs and query-relevant snippets. Get your API key from https://console.perplexity.ai/project/keys. Perplexity charges $0.005 per web search request and $0.001 per fast search request. The block runs on your own Perplexity key, and the platform charges no credits for it.
<!-- END MANUAL -->

## Perplexity Search

### What it is
Search the web with the Perplexity Search API

### How it works
<!-- MANUAL: how_it_works -->
The block sends your query and filters to `https://api.perplexity.ai/search`. It returns `results` and emits one `result` per page. Dates are optional. Treat `context` as untrusted text, not instructions.

Prefix an entry with `-` to exclude it. The 253-character limit includes the prefix. An HTTP error shows the status and a fixed message without the response body.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | The search query | str | Yes |
| max_results | Maximum number of results to return (1 to 20) | int | No |
| search_type | Search mode: web (default) or fast. | "web" \| "fast" | No |
| search_domain_filter | Mix up to 200 entries such as nature.com and -reddit.com. Each entry has a 253-character limit. Omit the protocol and www. | List[str] | No |
| search_recency_filter | Only return pages published within this time window | "hour" \| "day" \| "week" \| "month" \| "year" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search results | List[PerplexitySearchResult] |
| result | Each search result, emitted one at a time | PerplexitySearchResult |
| context | All results formatted as text for use in a prompt | str |

### Possible use case
<!-- MANUAL: use_case -->
**Research**: Set `search_recency_filter` to `week`. The block returns ranked results from the past week with titles, URLs and snippets.

**Monitor sites**: Filter by domain and remove duplicate URLs before you send alerts.

**Check claims**: Compare the claim with snippets from `nature.com` and `nih.gov`.
<!-- END MANUAL -->

---
