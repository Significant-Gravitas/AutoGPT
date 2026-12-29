---
description: Track a package sent with a ShipStation label.
layout:
  description:
    visible: false
---

# ShipStation Tracking
<!-- MANUAL: file_description -->
Follow a package sent with a label bought in ShipStation.
<!-- END MANUAL -->

## ShipStation Track Package

### What it is
See where a package is and when it should arrive, by tracking number or label. Only for labels bought in this ShipStation account.

### How it works
<!-- MANUAL: how_it_works -->
Takes a label ID or a tracking number and returns the package's status, expected delivery and events. It finds the label in the account first, so it only tracks packages whose label was bought there. Times are in UTC unless `time_zone` is given.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| tracking_number | Give this or the label ID | str | No |
| label_id | From List ShipStation Labels, e.g. se-324658 | str | No |
| time_zone | What to show times in, e.g. America/Chicago. Empty means UTC | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| status | accepted, in_transit, delivered, exception, delivery_attempted, not_yet_with_carrier, at_collection_point or unknown | str |
| description | The status in the carrier's words | str |
| problem | What went wrong, if anything did | str |
| expected_on | Expected delivery day, if known | str |
| delivered_at | When it was delivered, in the time zone given, or else in UTC | str |
| shipped_on | Day it was shipped, if known | str |
| tracking_number | The carrier's number | str |
| tracking_url | The carrier's page, if any | str |
| events | Where it has been, as ShipStation orders them | List[TrackingEvent] |
| label_id | The package's label | str |
| is_test | True for a sandbox label, which follows no real package | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Where Is My Order**: Answer a customer's question with the package's latest status.

**Late Parcels**: Check yesterday's shipments for delivery problems.
<!-- END MANUAL -->

---
