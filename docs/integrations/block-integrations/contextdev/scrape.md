---
description: Extract clean Markdown content from any web page URL using Context.dev, supporting both keyless anonymous mode and authenticated API key mode.
layout:
  description:
    visible: false
---

# Context.dev Scrape
<!-- MANUAL: file_description -->
Extract clean Markdown content from any web page URL using Context.dev, supporting both keyless anonymous mode and authenticated API key mode.
<!-- END MANUAL -->

[Context.dev on AutoGPT](https://agpt.co/integrations/contextdev/)

## Context Dev Scrape

### What it is
Scrape a web page into clean Markdown using Context.dev.

### How it works
<!-- MANUAL: how_it_works -->
Sends a `POST https://api.context.dev/v1/web/scrape` request with `{"url": url, "formats": {"markdown": true}}`. Anonymous mode omits the `Authorization` header, while API Key mode attaches a Bearer token for higher rate limits. The extracted Markdown is sanitized and returned as `content` alongside the resolved `url` and `request_id`.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| auth | Authentication mode. Anonymous works with no API key; API Key unlocks higher rate limits. | "anonymous" \| "api_key" | No |
| url | URL of the web page to scrape into clean Markdown. | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| url | Resolved URL of the scraped page. | str |
| content | Extracted Markdown content. | str |
| request_id | Context.dev request ID for debugging. | str |

### Possible use case
<!-- MANUAL: use_case -->
Fetch and convert documentation pages, articles, or search result URLs into clean Markdown for downstream summarization or question answering.
<!-- END MANUAL -->

---
