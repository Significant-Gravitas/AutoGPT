---
description: Run a TinyFish web agent on a site with a goal in plain language and get the result.
layout:
  description:
    visible: false
---

# TinyFish Agent
<!-- MANUAL: file_description -->
Run [TinyFish](https://www.tinyfish.ai) web agents: give a starting URL and a goal in plain language, and the agent works through the site in a cloud browser. Connect your own TinyFish API key (create one at agent.tinyfish.ai/api-keys) and select it on the block; the platform's shared key can't run it. Agent runs are billed to the TinyFish account per step.
<!-- END MANUAL -->

## TinyFish Web Agent

### What it is
Give a TinyFish web agent a starting URL and a goal; it works through the site in a cloud browser and returns the result

### How it works
<!-- MANUAL: how_it_works -->
The block sends `POST https://agent.tinyfish.ai/v1/automation/run` with the starting URL, the goal and the browser profile, authenticated with the `X-API-Key` header, and waits for the run to finish (up to 10 minutes). `stealth` uses an anti-detection browser for sites with bot protection, and `proxy_country` routes the browser through a proxy in that country. The block does not retry, since a retry would start a second billed run. When the run completes it outputs the agent's `result`, the `run_id` and the number of steps; a run that ends with any other status raises a block error with TinyFish's message. A goal can click through, fill in and submit forms on the target site, so the block is treated as having external effects.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| url | The page the agent starts on | str | Yes |
| goal | What the agent should do, in plain language. Say what to return and in what shape, e.g. 'Return a JSON array of the first 5 products with name and price' | str | Yes |
| browser_profile | Use stealth for sites with bot protection | "lite" \| "stealth" | No |
| proxy_country | Two-letter country code to route the browser through a proxy in that country, e.g. US | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| result | What the agent returned | Result |
| status | The final run status | str |
| run_id | The TinyFish run ID | str |
| num_of_steps | How many steps the agent took | int |

### Possible use case
<!-- MANUAL: use_case -->
**Data behind forms**: Search a site's own search form and extract the result list as JSON.

**Multi-step lookups**: Open a listing, page through results and return the fields you name.

**Sites without an API**: Collect order or availability details from a site that only has a web interface.
<!-- END MANUAL -->

---
