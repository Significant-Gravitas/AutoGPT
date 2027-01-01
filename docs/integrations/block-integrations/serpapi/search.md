---
description: Blocks for searching Google through SerpApi.
layout:
  description:
    visible: false
---

# SerpApi Search
<!-- MANUAL: file_description -->
Blocks for searching Google with SerpApi, which returns Google's results page as structured data.
<!-- END MANUAL -->

## SerpApi Google Search

### What it is
Searches Google with SerpApi and returns the ranked organic results and Google's direct answer

### How it works
<!-- MANUAL: how_it_works -->
The block sends your query to SerpApi's Google engine and returns the organic results from the first results page in Google's own ranking, each with its position, title, link, snippet and, when Google shows them, the site name and date. You can run the search from a `location` (such as `Austin, Texas`) and set the `country` and `language` codes Google uses; SerpApi rejects values it doesn't support with an error naming the input.

Beyond the `results` list (also emitted one `result` at a time), the block emits Google's direct `answer` when the page has one, such as a conversion or a featured snippet, and a `context` string with the results formatted as markdown for an LLM block. A query Google has no results for returns an empty list.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | The search query | str | Yes |
| location | Where the search should come from, e.g. 'Austin, Texas' | str | No |
| country | Two-letter Google country code (gl), e.g. 'us' or 'de' | str | No |
| language | Two-letter Google language code (hl), e.g. 'en' or 'de' | str | No |
| max_results | Maximum number of organic results to return, from the first results page | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | Organic results, in the order Google ranked them | List[SerpApiOrganicResult] |
| result | Single organic result | SerpApiOrganicResult |
| answer | The direct answer Google shows above the results | str |
| context | A formatted string of the results ready for LLMs | str |

### Possible use case
<!-- MANUAL: use_case -->
**Rank Tracking**: Check where a site ranks for a query from a given location or country.

**Grounded Answers**: Feed `context` into an LLM block so it answers from what Google shows today.

**Link Collection**: Gather the top-ranked pages on a topic and pass each `result` to a scraping block.
<!-- END MANUAL -->

---
