# Context.dev Scrape
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

[Context.dev on AutoGPT](https://agpt.co/integrations/contextdev/)

## Context Dev Scrape

### What it is
Scrape a web page into clean Markdown using Context.dev.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---
