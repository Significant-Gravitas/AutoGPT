---
description: Void a ShipStation label that won't be used.
layout:
  description:
    visible: false
---

# ShipStation Void Label
<!-- MANUAL: file_description -->
Cancel a label that won't be used.
<!-- END MANUAL -->

## Ship Station Void Label

### What it is
Void a ShipStation label that won't be used. This can't be undone. For a label already paid for, it also asks the carrier for a refund, which the carrier can refuse.

### How it works
<!-- MANUAL: how_it_works -->
Asks the carrier to void the label. If it is already paid for, that also asks for a refund, which the carrier can refuse. `voided` says whether it worked, and `message` what the carrier said. A label that is too old or already scanned can't be voided. This can't be undone.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| label_id | From List ShipStation Labels, e.g. se-396884371 | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| voided | False if the carrier refused: the label is still good | bool |
| message | What the carrier said, often about the refund | str |
| label_id | The label it was about | str |

### Possible use case
<!-- MANUAL: use_case -->
**Cancelled Order**: Void the label when an order is cancelled before pickup.

**Wrong Service**: Void a label bought by mistake, then buy the right one.
<!-- END MANUAL -->

---
