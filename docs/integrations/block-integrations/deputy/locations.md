---
description: List the locations and areas in a Deputy account.
layout:
  description:
    visible: false
---

# Deputy Locations
<!-- MANUAL: file_description -->
Look up the locations in a Deputy account and the areas shifts are scheduled in.
<!-- END MANUAL -->

## Deputy List Locations

### What it is
List the locations in Deputy and the areas in each, whose IDs the other Deputy blocks take. Shows only what the connected person may see in Deputy.

### How it works
<!-- MANUAL: how_it_works -->
Returns every location the connected person may see, each with its areas and their IDs. Archived ones are left out unless `include_archived` is on.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| include_archived | Also list archived locations and areas | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| locations | Sorted by name, each with its areas | List[Location] |
| has_more | True when Deputy has more than could be read in one run | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Pick an Area**: Find the area a new shift belongs in, such as the kitchen at one branch.

**Per-Location Reports**: Loop over the locations to report on each one.
<!-- END MANUAL -->

---
