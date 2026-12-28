---
description: Find a third-party tool on AI/ML API by what you need done, and look up its inputs and price before you run it.
layout:
  description:
    visible: false
---

# AI/ML API Tools Catalog
<!-- MANUAL: file_description -->
Find one of the third-party tools on [AI/ML API](https://aimlapi.com) (social media, shopping, maps, SEO, web search, scraping), and look up its inputs and price before running it with AI/ML API Tools Run. Both blocks are free. Needs your own AI/ML API key from [aimlapi.com/app/keys](https://aimlapi.com/app/keys).
<!-- END MANUAL -->

## AI/ML API Tools Inspect

### What it is
Look up one of AI/ML API's tools before running it: the inputs it takes and what a run costs. Free.

### How it works
<!-- MANUAL: how_it_works -->
The block sends the tool's id to `POST https://tools.aimlapi.com/v1/tools/inspect` and returns the JSON schema of the inputs the tool takes and its price. An id that isn't shaped like a tool id is refused before anything is sent. AI/ML API's note on the tool's health is passed on as it is; a tool it calls healthy can still be unavailable when you run it. A request that gets no answer, a server error or a rate limit is sent again, up to three times in all.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| tool | The tool's id, e.g. 'web/search', as AI/ML API Tools Search lists it. | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tool | The tool's id, to pass on to a run. | str |
| input_schema | The inputs the tool takes, as a JSON schema. | Dict[str, Any] |
| price_usd | The listed price of a run in USD. Emitted only when it has one. | float |
| pricing | How the price is worked out. Emitted only when AI/ML API says. | Dict[str, Any] |
| health | How the tool has been working, by AI/ML API's own account. Emitted only when it says. | Health |

### Possible use case
<!-- MANUAL: use_case -->
**Building a run**: Read which inputs a tool takes before you wire up AI/ML API Tools Run.

**Checking the price**: Look up what a run costs, and set the run's `max_cost_usd` just above it.
<!-- END MANUAL -->

---

## AI/ML API Tools Search

### What it is
Search AI/ML API's third-party tools (social media, shopping, maps, SEO, web search, scraping) by what you need done, with prices. Free; run a tool you find with AI/ML API Tools Run.

### How it works
<!-- MANUAL: how_it_works -->
The block sends your query to `POST https://tools.aimlapi.com/v1/tools/search` and returns the matching tools, each with its id, what it does and its price. Search for the job you need done, such as 'tiktok profile'. A request that gets no answer, a server error or a rate limit is sent again, up to three times in all.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | What the tool should do, e.g. 'tiktok profile' or 'amazon reviews'. | str | Yes |
| limit | How many tools to return. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tools | The matching tools, with what each does and costs. | List[AimlTool] |

### Possible use case
<!-- MANUAL: use_case -->
**Finding a source**: Find a tool that reads Amazon reviews, TikTok profiles or Google Maps places.

**Comparing prices**: See what several tools for the same job cost before you pick one.
<!-- END MANUAL -->

---
