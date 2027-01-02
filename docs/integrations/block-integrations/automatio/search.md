---
description: Blocks that search the web with Automatio.
layout:
  description:
    visible: false
---

# Automatio Search
<!-- MANUAL: file_description -->
Blocks that search the web with Automatio.
<!-- END MANUAL -->

## Automatio Search

### What it is
Searches the web with Automatio and returns the title, address and a short preview of each page

### How it works
<!-- MANUAL: how_it_works -->
The block sends the query, and the country if set, to Automatio's search tool with your API key. It keeps the first `max_results` results and yields them as a list and one by one. Automatio charges the key's owner per call.

`max_results` takes 1 to 20 and defaults to 5. When nothing is found, the block yields an empty `results` list and no `result`. A refused request, such as a rejected key or an empty credit balance, is raised as a block error.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | The search query | str | Yes |
| max_results | Maximum number of results to return | int | No |
| country | Two-letter country code for local results (e.g. de) | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| results | List of search results | List[AutomatioResult] |
| result | Each result, one by one | AutomatioResult |

### Possible use case
<!-- MANUAL: use_case -->
**Research sources**: Find current pages on a topic before an AI block summarizes them, with their addresses as sources.

**Local results**: Set the country code to search as a reader in that country would.

**Read what you found**: Pass each result's address to the Automatio Read Page block.
<!-- END MANUAL -->

---
