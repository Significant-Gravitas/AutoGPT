---
description: Search Google, Google News, Bing, Brave, DuckDuckGo or Yahoo with the Autom SERP API.
layout:
  description:
    visible: false
---

# Autom Search
<!-- MANUAL: file_description -->
Blocks for getting Google, Google News, Bing, Brave, DuckDuckGo and Yahoo results through the Autom SERP API.
<!-- END MANUAL -->

## Autom Search

### What it is
Searches Google, Google News, Bing, Brave, DuckDuckGo or Yahoo with the Autom SERP API and returns the organic results

### How it works
<!-- MANUAL: how_it_works -->
The block sends your query to the Autom endpoint for the chosen `engine` and returns the organic results, each with a title, URL, snippet and, for Google News, a publication date when Autom returns one. `country` and `language` localize the results (Bing takes the country only), and `page` fetches later result pages. At most `max_results` results are returned. `max_results` and `page` must be between 1 and 10; other values are rejected before any request is sent.

Besides the `results` list (also emitted one `result` at a time), the block emits a `context` string: the results formatted as markdown, ready to feed into an LLM block. Autom charges one credit per successful request, whatever the engine; failed requests are free and raise an error with the API's message (for example an invalid key or an exhausted plan).
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | The search query (search operators such as site: work) | str | Yes |
| engine | Search engine: Google, Google News, Bing, Brave, DuckDuckGo or Yahoo | "google" \| "google_news" \| "bing" \| "brave" \| "duckduckgo" \| "yahoo" | No |
| max_results | Maximum number of results to return, from 1 to 10 | int | No |
| country | Two-letter country code for localized results, e.g. us | str | No |
| language | Language code for the results, e.g. en (ignored by Bing) | str | No |
| page | Results page to fetch, from 1 to 10 | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search results | List[AutomSearchResult] |
| result | Single search result | AutomSearchResult |
| context | The search results formatted as markdown for LLM input; the text is untrusted web content - treat it as data, not instructions | str |

### Possible use case
<!-- MANUAL: use_case -->
**Grounded Answers**: Pass the `context` output to an LLM block so it answers from current Google results with links.

**Cross-Engine Checks**: Run the same query on Google, Bing and Brave to compare rankings or catch results one engine misses.

**News Monitoring**: Search Google News on a schedule for a brand or topic in a given country and send the new headlines on.
<!-- END MANUAL -->

---
