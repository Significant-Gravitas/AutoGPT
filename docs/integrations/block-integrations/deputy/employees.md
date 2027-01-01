---
description: Look up the staff in a Deputy account.
layout:
  description:
    visible: false
---

# Deputy Employees
<!-- MANUAL: file_description -->
Look up the people in a Deputy account, with the IDs the other Deputy blocks take.
<!-- END MANUAL -->

## Deputy List Employees

### What it is
List the employees in Deputy with their IDs and main location. Shows only the people the connected person may see in Deputy, and no pay or personal details.

### How it works
<!-- MANUAL: how_it_works -->
Reads the people the connected person may see in Deputy, optionally by part of a name. Returns each one's ID, name, main location and whether they are archived. Contact details, pay and birth dates are left out. `has_more` says when the list was cut short.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| limit | The most to return at once | int | No |
| offset | next_offset from the last run, for the next page. Keep the other inputs the same | int | No |
| name_contains | Only people whose name in Deputy contains this | str | No |
| main_location | Name or ID of a location. Only people based there, not everyone who can work there | str | No |
| status | archived: people who have left | "active" \| "archived" \| "any" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when the list was cut short and there may be more | bool |
| next_offset | Pass as offset for the next page; left out on the last page | int |
| employees | Sorted by name | List[Employee] |

### Possible use case
<!-- MANUAL: use_case -->
**Find an ID**: Look up the person a shift is for before scheduling them.

**Staff List**: Keep a sheet of who works at which location up to date.

**New Starters**: Check that a new hire has been added to Deputy.
<!-- END MANUAL -->

---
