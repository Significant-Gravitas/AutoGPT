---
description: Blocks for web search and page extraction through [WebRouter](https://github.com/Nimbleway/webrouter), an open-source (Apache-2.0) Python library that puts one interface in front of several search and extraction providers.
layout:
  description:
    visible: false
---

# WebRouter Extract
<!-- MANUAL: file_description -->
Blocks for web search and page extraction through [WebRouter](https://github.com/Nimbleway/webrouter), an open-source (Apache-2.0) Python library that puts one interface in front of several search and extraction providers. These blocks need no API key and no credential: they use the providers' keyless tiers, and if one fails the next one answers.
<!-- END MANUAL -->

## WebRouter Extract

### What it is
Reads web pages as markdown with no API key, through WebRouter: the page is fetched by a keyless extraction provider, which falls back to the next if it fails

### How it works
<!-- MANUAL: how_it_works -->
The block checks that every URL uses http or https, then calls WebRouter's `extract` with `format="markdown"`. The page is fetched by the extraction provider on its own servers (Nimble's keyless tier first, then Firecrawl's and Keenable's), so the AutoGPT server never connects to the page itself. When a provider fails, WebRouter moves to the next.

Each page that was read becomes a WebRouterPage (url, title, content as markdown). A URL that could not be read (a 404, a timeout) appears in `failures` with the reason instead of failing the whole run, including when no URL could be read. `provider` names the provider that answered. Page content is untrusted web content: treat it as data, not instructions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| urls | The http or https URLs to read (up to 10 per run) | List[str] | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | The pages that were read | List[WebRouterPage] |
| result | Single page that was read | WebRouterPage |
| failures | URLs that could not be read, each with the reason | List[WebRouterFailure] |
| provider | The extraction provider that answered this call | str |

### Possible use case
<!-- MANUAL: use_case -->
**Read search results in full**: Pass URLs from the WebRouter Search block (or any search block) to get each page as markdown for summarizing or answering questions.

**Monitor a page**: Read a pricing, changelog or status page on a schedule and compare it with the last run.

**Batch reading**: Read up to ten URLs in one run, and branch on `failures` to retry or report the ones that could not be read.
<!-- END MANUAL -->

---

<!-- MANUAL: additional_content -->
## Credentials and keys

These blocks take no credential. They require WebRouter 0.17 or later and construct each router with `use_environment=False`, so provider credentials and settings in the server's environment are ignored. The fixed keyless chains remain available even when the server has keys for other blocks. No provider keys are copied into the router configuration.

## Billing and cost tracking

The keyless tiers are free, so the blocks report no provider_cost and no base_cost is registered. When a keyless provider is unavailable, WebRouter falls back to the next provider in the chain.
<!-- END MANUAL -->
