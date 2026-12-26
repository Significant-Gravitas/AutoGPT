---
description: Block for listing a Square business's locations, with the currency and time zone of each.
layout:
  description:
    visible: false
---

# Square Locations
<!-- MANUAL: file_description -->
Block for listing a Square business's locations, with the currency and time zone of each. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. Removing the connection ends AutoGPT's access through it; to remove AutoGPT from the whole business, for everyone connected to it, remove it in the Square Dashboard. A sandbox app's keys need `SQUARE_USE_SANDBOX=true` and production keys need it `false`; a connection made on one stops working on the other until it is reconnected. Removing a connection here ends only that connection's access, so coworkers connected to the same Square account keep theirs. To disconnect AutoGPT from the Square account completely, for everyone, remove it from the account's connected apps in Square.
<!-- END MANUAL -->

## Square List Locations

### What it is
List a Square business's locations, with the currency and time zone of each, to pick the one other Square blocks should use.

### How it works
<!-- MANUAL: how_it_works -->
Reads every location of the connected Square account in one request, closed ones included, with its ID, currency, time zone, country and phone number. When exactly one location is active, its ID is also returned as `location_id`. The other Square blocks take a location's name or ID, and need neither when only one is active.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| locations | Every location, closed ones included, with currency and time zone | List[SquareLocation] |
| location_id | The ID when exactly one location is active | str |

### Possible use case
<!-- MANUAL: use_case -->
**Pick a Shop**: Let someone with several shops choose which one a report is about.

**Right Hours**: Look up a shop's time zone before scheduling its daily report.

**One Report Each**: Run a sales summary for every location in turn.
<!-- END MANUAL -->

---
