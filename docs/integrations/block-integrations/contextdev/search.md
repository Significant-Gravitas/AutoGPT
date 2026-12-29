# Context.dev Search
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

[Context.dev on AutoGPT](https://agpt.co/integrations/contextdev/)

## Context Dev Search

### What it is
Search the web using Context.dev (works keyless or with an API key).

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| auth | Authentication mode. Anonymous works with no API key (up to 10 results); API Key unlocks up to 100 results and higher limits. | "anonymous" \| "api_key" | No |
| query | Search query (up to 500 characters). | str | Yes |
| max_results | Maximum number of results to return (1-10 anonymous, 1-100 with API key). | int | No |
| include_domains | Optional list of domains to include in search results. | List[str] | No |
| exclude_domains | Optional list of domains to exclude from search results. | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search result objects from Context.dev. | List[Dict[str, Any]] |
| result | Each search result emitted individually. | Dict[str, Any] |
| context | Formatted text summary of all search results. | str |
| request_id | Context.dev request ID for debugging. | str |

### Possible use case
<!-- MANUAL: use_case -->
_Add practical use case examples here._
<!-- END MANUAL -->

---
