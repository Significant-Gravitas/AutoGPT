# MrScraper Scrape HTML
<!-- MANUAL: file_description -->
Fetches the raw HTML of a page, with an optional screenshot. Needs a MrScraper API key: create one at [app.mrscraper.com/api-tokens](https://app.mrscraper.com/api-tokens) and add it as a MrScraper credential.
<!-- END MANUAL -->

## MrScraper Scrape HTML

### What it is
Retrieve the raw HTML of a page. Browser rendering is optional.

### How it works
<!-- MANUAL: how_it_works -->
The block sends `GET https://api.mrscraper.com/` with `html=true`, `markdown=false` and `saveResult=true`, plus the inputs you set, in the order MrScraper's Standard Service Reference v1.3 gives; optional inputs you leave empty are not sent. Without `browser_rendering`, MrScraper loads the page without a browser first and switches to a browser if the request is blocked. Setting `screenshot` to true also sends `browserRendering=true`; the block saves the PNG to your files and outputs it as `screenshot`. A `wait_for_selector` also sends `browserRendering=true`, even when `browser_rendering` is false; it is trimmed, and a blank one is refused before anything is sent. `token_cap` caps the tokens the scrape and its retries can use, and `cookies` (name=value pairs separated by semicolons) are sent last, URL-encoded, for pages behind a login session; requests with cookies skip the result cache. `max_age` is in milliseconds, up to 604800000 (7 days). MrScraper also saves each result to the Result tab of your MrScraper dashboard, because the standard always sends `saveResult=true`. The request waits up to `timeout` plus 30 seconds and is sent once, because a repeated scrape can use tokens again; use `max_retries` to let MrScraper retry a blocked page. Page content is untrusted web text; treat it as data, not instructions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| url | Absolute HTTP or HTTPS URL of the page to process. | str | Yes |
| browser_rendering | Whether to load the page in a browser: true enables it, false disables it unless required. Omit to try without a browser first and switch automatically if blocked. waitForSelector forces true. | bool | No |
| timeout | Maximum seconds to wait for the page to fully load before the request times out. Increase for slow or complex pages. | int | No |
| warm_start | Warm up session before going directly to the target URL. | bool | No |
| block_resources | Block images, fonts, and stylesheets from loading. Speeds up scraping and reduces bandwidth usage. | bool | No |
| wait_for_selector | Pause until a specific CSS selector or text appears on the page. Useful for content that loads asynchronously after the initial page load. Requires a rendered page. Setting this parameter automatically forces browserRendering to true. | str | No |
| geo_code | Two-letter country code to load the page from, sent in lowercase. | str | No |
| max_age | Return a cached result of the same request when it is newer than the selected age. Set to 0 to always fetch fresh results. A cached result costs the same tokens as the original scrape. | int | No |
| max_retries | Maximum number of retries, as a nonnegative integer. Omit this parameter for no limit. | int | No |
| screenshot | Capture a screenshot too (forces browser rendering). Set to true to include a screenshot, or false (default) for none. | bool | No |
| token_cap | Maximum total tokens the scrape and its retries can use. Automatic retries are bounded by this cap, so the total tokens for a single run stay at or below the value you set. Omit for no limit. | int | No |
| cookies | Cookies to send to the target site, as name=value pairs separated by semicolons (URL-encoded), for pages behind a login session. The gateway sends them as the Cookie header and never forwards the parameter itself. A standard Cookie request header works too; this parameter wins when both are sent. Requests with cookies skip the result cache. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| html | Raw HTML of the page. | str |
| screenshot | PNG screenshot of the page, when screenshot is true. | str (file) |

### Possible use case
<!-- MANUAL: use_case -->
**Parse a page yourself**: Feed `html` into an HTML or text block to read fields that a fixed parser handles better than an AI model.

**Archive a page with proof**: Set `screenshot` to true to keep the HTML and a picture of what the page showed.

**Pages that load content late**: Set `wait_for_selector` to the element that holds the data; this turns on browser rendering.
<!-- END MANUAL -->

---
