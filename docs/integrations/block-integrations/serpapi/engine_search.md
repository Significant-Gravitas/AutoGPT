---
description: Blocks for running a search on any of SerpApi's engines and getting the engine's structured JSON back.
layout:
  description:
    visible: false
---

# SerpApi Engine Search
<!-- MANUAL: file_description -->
Blocks for running a search on any of SerpApi's engines and getting the engine's results as JSON.
<!-- END MANUAL -->

## SerpApi Engine Search

### What it is
Runs a search on any SerpApi engine, such as Google News, Shopping, Jobs, Scholar, YouTube or Amazon, and returns its JSON

### How it works
<!-- MANUAL: how_it_works -->
The block runs one search on the SerpApi `engine` you name and outputs the engine's whole JSON response, plus the `search_id` SerpApi gives the search. The `query` is sent as `q`; engines that name their query differently, such as YouTube's `search_query`, take it in `parameters` along with any other engine parameter. The parameters and response fields of each engine are listed at [serpapi.com/search-api](https://serpapi.com/search-api).

The block sets `engine`, `api_key` and `output` itself and ignores them in `parameters`, as it does `async`, since it returns only finished searches, and `json_restrictor`, since it returns the full JSON.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| engine | SerpApi engine, e.g. google_news, google_shopping, google_jobs, google_scholar, youtube or amazon (serpapi.com/search-api) | str | No |
| query | The search query, sent as q; leave empty for engines that name it differently and put it in parameters | str | No |
| parameters | Other parameters for the engine, e.g. {'location': 'Austin, Texas', 'hl': 'en'} | Dict[str, str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| response | The engine's full JSON response | Dict[str, Any] |
| search_id | SerpApi's ID for this search | str |

### Possible use case
<!-- MANUAL: use_case -->
**News Monitoring**: Search `google_news` for a company and pass the stories to an LLM block for a summary.

**Price Checks**: Search `google_shopping` or `amazon` for a product and compare prices and sellers.

**Job Research**: Search `google_jobs` for a role and location to collect current postings.
<!-- END MANUAL -->

---
