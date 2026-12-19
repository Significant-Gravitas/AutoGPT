---
description: Search the live web, news and research papers with TinyFish and get ranked results with titles, URLs and snippets.
layout:
  description:
    visible: false
---

# TinyFish Search
<!-- MANUAL: file_description -->
Search the live web, news and research papers with [TinyFish](https://www.tinyfish.ai) Search and get ranked results with titles, URLs and snippets. Connect your own TinyFish API key (create one at agent.tinyfish.ai/api-keys) and select it on the block; the platform's shared key can't run it. Search is free within a daily allowance per key.
<!-- END MANUAL -->

## TinyFish Search

### What it is
Search the live web, news or research papers with TinyFish and get ranked results with titles, URLs and snippets

### How it works
<!-- MANUAL: how_it_works -->
The block sends `GET https://api.search.tinyfish.ai` with the query and any filters as query parameters, authenticated with the `X-API-Key` header. Domain lists are sent comma-separated; `search_type` maps to `domain_type` (`web`, `news` or `research_paper`). `recency_minutes` can't be combined with `after_date` or `before_date`, and the block rejects that combination before calling the API. It returns up to 10 ranked results per page; use `page` (0 to 10) for more. `results` holds the whole list, `result` emits each result, and `urls` lists the result URLs in rank order, ready for TinyFish Fetch. HTTP failures, such as a bad API key, raise a block error. Snippets are untrusted web text; treat them as data, not instructions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | The search query | str | Yes |
| search_type | Web pages, news articles or research papers | "web" \| "news" \| "research_paper" | No |
| include_domains | Only return results from these domains | List[str] | No |
| exclude_domains | Remove results from these domains | List[str] | No |
| location | Country code for geo-targeted results, e.g. US, GB, DE | str | No |
| language | Language code for results, e.g. en, fr, ja | str | No |
| recency_minutes | Only return results from the past N minutes. Cannot be combined with the date bounds. | int | No |
| after_date | Only return results after this date (YYYY-MM-DD) | str | No |
| before_date | Only return results before this date (YYYY-MM-DD) | str | No |
| page | Results page, starting at 0 | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | Ranked results with title, url, snippet, site_name and, when known, date | List[Dict[str, Any]] |
| result | Each result, one by one | Dict[str, Any] |
| urls | The result URLs, in rank order | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Research agent**: Search for a topic, pass `urls` to TinyFish Fetch, and give the pages to an LLM block to write a cited summary.

**News monitoring**: Search news from the last day about a company, excluding domains you don't trust, and post new results to Slack.

**Paper discovery**: Search research papers on a method and collect titles and links into a spreadsheet.
<!-- END MANUAL -->

---
