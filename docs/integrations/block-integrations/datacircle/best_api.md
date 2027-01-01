# Datacircle Best API
<!-- MANUAL: file_description -->
Find the best GTM APIs with Datacircle's open API (https://api.datacircle.dev/v1), which needs no account or key. Datacircle benchmarks all the GTM APIs and puts the results on its website, https://datacircle.dev.
<!-- END MANUAL -->

## Datacircle Best API

### What it is
Find the best GTM API for a kind of data, such as an email finder or a scraper, with Datacircle, which benchmarks all the GTM APIs. Its rankings are at https://datacircle.dev, and its open API needs no account or key.

### How it works
<!-- MANUAL: how_it_works -->
Calls `GET /apis/{slug}/best` on https://api.datacircle.dev/v1 and returns that API's plans, the best score first. Each plan has its provider, its name, its score out of 100, what 1,000 items cost (calls or results, by plan) and the provider's website. A blank slug fails at once, and a slug Datacircle doesn't know fails with the list of every slug.

The API takes 60 calls a minute from one address. On a 429 the block waits the seconds `Retry-After` gives (at most 60) and tries again, twice at most, then says how many seconds to wait. Any 5xx is tried again too.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| slug | The kind of API, such as email-finder, linkedin-profile or web-scraping. Every slug is listed at https://api.datacircle.dev/v1/apis | str | Yes |
| limit | How many plans to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| api | The API's name, such as Employee email | str |
| plans | The best plans, the best first, each with its provider, its score out of 100 and what 1,000 items cost (calls or results, by plan) | List[Dict[str, Any]] |
| best_page | Link to the API's ranking on datacircle.dev | str |

### Possible use case
<!-- MANUAL: use_case -->
**Pick a Provider**: Before an agent enriches a list of leads, find the email finder with the best score and what 1,000 emails cost.

**Compare Prices**: Get the top 10 plans for LinkedIn profiles and keep the cheapest one above the score you want.

**Watch for Changes**: Check every week whether the best plan changed for the APIs your agents use.
<!-- END MANUAL -->

---
