---
description: Publish updates, events and offers on a business's Google profile, shown on Search and Maps.
layout:
  description:
    visible: false
---

# Google Business Profile Posts
<!-- MANUAL: file_description -->
A block that publishes posts on a business's Google profile. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile Create Post

### What it is
Publishes a post on a business's Google profile, shown on Search and Maps: a news update, an event or an offer, with an optional photo and button such as Book or Order.

### How it works
<!-- MANUAL: how_it_works -->
Creates a post with Google's My Business API. An update is plain news; an event or an offer needs a title, a start and an end, written as a date or a date and time in the business's own time zone, where a date alone covers that whole day. A post can carry one photo from a public link and a button such as Book, Order or Call; an offer shows its coupon code, redemption link and terms instead of a button. Google reviews posts and rejects ones that break its content policies, which the post's state shows.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| text | What the post says | str | Yes |
| post_type | A news update, an event or an offer | "update" \| "event" \| "offer" | No |
| button | The post's button, if any | "none" \| "book" \| "order" \| "shop" \| "learn_more" \| "sign_up" \| "call" | No |
| button_url | Where the button goes; not needed for call | str | No |
| image_url | A public link to a JPG or PNG photo for the post | str | No |
| title | The event's or offer's title | str | No |
| starts_at | When the event or offer starts: YYYY-MM-DD or YYYY-MM-DDTHH:MM | str | No |
| ends_at | When it ends: YYYY-MM-DD or YYYY-MM-DDTHH:MM | str | No |
| coupon_code | An offer's coupon code | str | No |
| redeem_url | Where to redeem an offer online | str | No |
| terms | An offer's terms and conditions | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| post | The published post | BusinessPost |

### Possible use case
<!-- MANUAL: use_case -->
**Weekly Specials**: Post this week's specials every Monday.

**Event Promotion**: Announce a class, tasting or open day with a Book button.

**Limited-Time Offers**: Publish a discount with its coupon code and end date.
<!-- END MANUAL -->

---
