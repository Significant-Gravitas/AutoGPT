---
description: List the businesses your Google account manages on Google Search and Maps, with their details, hours and links.
layout:
  description:
    visible: false
---

# Google Business Profile Locations
<!-- MANUAL: file_description -->
Blocks for the businesses your Google account manages on Google Search and Maps (Google Business Profile). The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google. List Google Business Profile Locations gives the location that every other Business Profile block takes.
<!-- END MANUAL -->

## Google Business Profile List Locations

### What it is
Lists the businesses your Google account manages on Google Search and Maps (Google Business Profile), with each one's address, phone, website, description, category, opening hours, holiday hours and links. Pass a location to the other Business Profile blocks.

### How it works
<!-- MANUAL: how_it_works -->
Lists the Business Profile accounts the Google account can use (its own, and any business groups it manages), then every location in each, through Google's Account Management and Business Information APIs. Each location comes back with the name the other Business Profile blocks take (`accounts/…/locations/…`), its address, phone numbers, website, description, primary category, open status, regular and special hours, and links to it on Maps and to its review form. A location listed under two accounts appears once.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| locations | Every location the account manages | List[BusinessLocation] |
| location | Each location | BusinessLocation |

### Possible use case
<!-- MANUAL: use_case -->
**Pick the Profile to Work On**: Find the location to pass to the reviews, hours or post blocks.

**Audit Listing Details**: Check every location's phone number, website and hours before a busy season.

**Work Across Locations**: Loop over each location of a chain to report on all of them.
<!-- END MANUAL -->

---
