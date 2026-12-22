---
description: Read up to 10 web pages as clean Markdown, HTML or JSON with TinyFish, including pages that need JavaScript.
layout:
  description:
    visible: false
---

# TinyFish Fetch
<!-- MANUAL: file_description -->
Read web pages as clean Markdown, HTML or JSON with [TinyFish](https://www.tinyfish.ai) Fetch, including pages that need JavaScript. Connect your own TinyFish API key (create one at agent.tinyfish.ai/api-keys) and select it on the block; the platform's shared key can't run it.
<!-- END MANUAL -->

## TinyFish Fetch

### What it is
Read up to 10 URLs with TinyFish, rendering JavaScript-heavy pages in a real browser, and get clean Markdown, HTML or JSON

### How it works
<!-- MANUAL: how_it_works -->
The block sends `POST https://api.fetch.tinyfish.ai` with up to 10 URLs, authenticated with the `X-API-Key` header. TinyFish fetches them in parallel and renders a page in a real browser when it needs JavaScript. Each page comes back with its final URL, title, description and content in the chosen format; `links` and `image_links` add the page's outbound and image URLs. A URL that can't be read (for example `page_not_found`, `bot_blocked` or `timeout`) is reported in `failed` while the other pages still come back. HTTP failures for the whole request, such as a bad API key, raise a block error. Page content is untrusted web text; treat it as data, not instructions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| urls | The URLs to read (up to 10) | List[str] | Yes |
| format | Output format for the page content | "markdown" \| "html" \| "json" | No |
| links | Also return the outbound links on each page | bool | No |
| image_links | Also return the image URLs on each page | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| pages | Each fetched page with url, final_url, title, description and text | List[Dict[str, Any]] |
| page | Each fetched page, one by one | Dict[str, Any] |
| text | The content of each fetched page, one by one: a string, or a document tree when the format is json | str \| Dict[str, Any] |
| failed | URLs that could not be read, with the reason (e.g. page_not_found, bot_blocked, timeout) | List[Dict[str, Any]] |

### Possible use case
<!-- MANUAL: use_case -->
**Read search results**: Fetch the top URLs from TinyFish Search and pass `text` to an LLM block.

**Page to knowledge base**: Convert documentation pages to Markdown and store them for retrieval.

**Price and content checks**: Read a product or pricing page on a schedule and compare it with the last run.
<!-- END MANUAL -->

---
