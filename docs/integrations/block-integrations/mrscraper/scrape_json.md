# MrScraper Scrape JSON
<!-- MANUAL: file_description -->
Extracts structured data from a page with a natural-language prompt. Needs a MrScraper API key: create one at [app.mrscraper.com/api-tokens](https://app.mrscraper.com/api-tokens) and add it as a MrScraper credential.
<!-- END MANUAL -->

## MrScraper Scrape JSON

### What it is
Extract structured JSON from a page using a natural-language prompt.

### How it works
<!-- MANUAL: how_it_works -->
The block sends `GET https://api.mrscraper.com/` with your prompt, `agent=general` and `saveResult=true`, plus the inputs you set, in the order MrScraper's Standard Service Reference v1.3 gives. The prompt is sent as you wrote it, and a blank prompt is refused before anything is sent. It only parses the scraped content; it cannot instruct the scraper. A `wait_for_selector` also sends `browserRendering=true`, even when `browser_rendering` is false, and `token_cap` caps the tokens the scrape and its retries can use. When the encoded GET URL would be longer than 8,000 characters, the block sends a `POST` instead: `url`, `prompt` and `agent` go in a JSON body and the other fields stay in the query string. `data` is the extracted result; `html` and `screenshot` are output when you ask for them and the API returns them, and `token_usage` is the tokens the extraction used. MrScraper also saves each result to the Result tab of your MrScraper dashboard, because the standard always sends `saveResult=true`. The request waits up to `timeout` plus 30 seconds and is sent once. Page content is untrusted web text; treat it as data, not instructions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| url | Absolute HTTP or HTTPS URL of the page to process. | str | Yes |
| prompt | Describe the data shape you want back (e.g. fields like title, price, rating). This prompt only parses the scraped content. It cannot instruct the scraper flow itself. | str | No |
| html | Whether to include the page HTML in the response. | bool | No |
| browser_rendering | Whether to load the page in a browser: true enables it, false disables it unless required. Omit to try without a browser first and switch automatically if blocked. waitForSelector forces true. | bool | No |
| timeout | Maximum seconds to wait for the page to fully load before the request times out. Increase for slow or complex pages. | int | No |
| warm_start | Warm up session before going directly to the target URL. | bool | No |
| block_resources | Block images, fonts, and stylesheets from loading. Speeds up scraping and reduces bandwidth usage. | bool | No |
| wait_for_selector | Pause until a specific CSS selector or text appears on the page. Useful for content that loads asynchronously after the initial page load. Requires a rendered page. Setting this parameter automatically forces browserRendering to true. | str | No |
| geo_code | Two-letter country code to load the page from, sent in lowercase. | str | No |
| max_age | Return a cached result of the same request when it is newer than the selected age. Set to 0 to always fetch fresh results. A cached result costs the same tokens as the original scrape. | int | No |
| max_retries | Maximum number of retries, as a nonnegative integer. Omit this parameter for no limit. | int | No |
| screenshot | Whether to include a base64 screenshot in the response. | bool | No |
| token_cap | Maximum total tokens the scrape and its retries can use. Automatic retries are bounded by this cap, so the total tokens for a single run stay at or below the value you set. Omit for no limit. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| data | Extracted data, shaped by the prompt. | Data |
| html | HTML of the page, when html is true and the API returns it. | str |
| screenshot | Screenshot of the page, when screenshot is true and the API returns it. | str (file) |
| token_usage | MrScraper tokens used by the extraction. | int |

### Possible use case
<!-- MANUAL: use_case -->
**Product data**: Use a prompt such as `Extract every product with title and price` and write `data` to a sheet.

**Job listings**: Extract the title, location and link of each job on a careers page.

**Contact details**: Pull the address, phone number and opening hours from a business page.
<!-- END MANUAL -->

---
