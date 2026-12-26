---
description: Add photos to a business's Google profile, such as its logo, cover, storefront, interior, products, food and team.
layout:
  description:
    visible: false
---

# Google Business Profile Photos
<!-- MANUAL: file_description -->
A block that adds photos to a business's Google profile. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile Add Photo

### What it is
Adds a photo to a business's Google profile on Search and Maps, as its logo, cover, or a photo of the outside, inside, products, food, team and more.

### How it works
<!-- MANUAL: how_it_works -->
Reads the photo, whether a workspace file, a data URI or a link, uploads it to Google and adds it to the location with Google's My Business API, filed under the category you choose, such as `LOGO`, `COVER`, `EXTERIOR` or `FOOD_AND_DRINK`. Google takes JPG and PNG photos from 10 KB to 5 MB, at least 250 pixels on each side, and reviews photos before showing them.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| photo | The photo: a JPG or PNG file or link, 10 KB to 5 MB | str (file) | Yes |
| category | Where it appears, e.g. EXTERIOR, INTERIOR, PRODUCT or LOGO | "ADDITIONAL" \| "COVER" \| "PROFILE" \| "LOGO" \| "EXTERIOR" \| "INTERIOR" \| "PRODUCT" \| "AT_WORK" \| "FOOD_AND_DRINK" \| "MENU" \| "COMMON_AREA" \| "ROOMS" \| "TEAMS" | No |
| description | A caption; Google ignores it on a cover photo | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| photo | The photo as Google saved it | BusinessPhoto |

### Possible use case
<!-- MANUAL: use_case -->
**New Products**: Add photos of new menu items or products as they launch.

**Fresh Storefront**: Replace old outside and inside photos after a refit.

**Brand Refresh**: Upload a new logo and cover photo after a rebrand.
<!-- END MANUAL -->

---
