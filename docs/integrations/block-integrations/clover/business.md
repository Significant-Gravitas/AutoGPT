---
description: Look up a Clover business's name, time zone and currency.
layout:
  description:
    visible: false
---

# Clover Business
<!-- MANUAL: file_description -->
Look up the Clover business that is connected. The Clover blocks work on the business someone connected through Clover's sign-in; self-hosted AutoGPT needs a Clover app's `CLOVER_CLIENT_ID` and `CLOVER_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Clover Get Business

### What it is
Get the connected Clover business's name, time zone and currency, e.g. to work out which day it is there.

### How it works
<!-- MANUAL: how_it_works -->
Reads the connected business's name, time zone and currency. The other Clover blocks use the same time zone for their days, so this shows which one that is.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| business | The connected business | CloverBusiness |
| name | Its name in Clover | str |
| time_zone | The time zone the other Clover blocks count days in | str |

### Possible use case
<!-- MANUAL: use_case -->
**Report Heading**: Put the business's name and currency at the top of a weekly report.

**Right Account**: Check which business is connected before changing anything in it.
<!-- END MANUAL -->

---
