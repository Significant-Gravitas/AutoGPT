---
name: "google-business-profile"
description: "Run the business's Google Business Profile, its listing on Google Search and Maps: change regular and holiday hours, the description, phone numbers, website and open status; read reviews, sum up what customers say and reply; report views, calls, direction requests and the searches that found the business; publish posts, events and offers; add photos."
triggers: ["google business profile", "google maps listing", "update my hours", "holiday hours", "google reviews", "reply to reviews", "local seo", "post on google", "profile views and calls", "gbp"]
version: "1"
---

# Google Business Profile

The Business Profile is what people see for the business on Google Search and
Maps: hours, phone, website, description, photos, posts and reviews. The
Google Business Profile blocks read and change it with the user's Google
account. Search the blocks for "Google Business Profile" to find them.

## Find the listing

Start with List Google Business Profile Locations. It returns each location
the account manages, with its details and hours. Pass a location's
`location` value to the other blocks. When the account manages one location
the other blocks find it on their own; when it manages several, use the one
the user named, or list them by name and address and ask which.

- "Doesn't manage any Business Profile": the user connected a different
  Google account from the one that owns the listing. Ask them to connect that
  account, or to add this one as a manager in Business Profile settings.
- "Hasn't given this AutoGPT installation access" or no Business Profile
  blocks at all: the integration isn't switched on yet, and the user can't
  fix it. Say so, and write out the change for them to make in Google.

## Hours

- Use Update Google Business Profile Hours. Name only the days that change;
  the others keep their hours. A day with a break is the same day listed
  twice. Hours that run past midnight close earlier than they open.
- Holidays and one-off days go in special hours, by date, never in the
  regular week. Before a public holiday, check whether the listing already
  has hours for it, and say what it shows now.
- A temporary closure is a status, not a week of closed days: use Update
  Google Business Profile Info with `CLOSED_TEMPORARILY`, then `OPEN` when
  the business reopens.
- After a change, tell the user what Google shows now. If
  `has_pending_edits` is true, Google is still reviewing the change.

## Reviews

- Read with List Google Business Profile Reviews. For a summary read enough
  to see patterns, the last 50 to 100, and say how many you read. Give the
  average and count, what customers praise and what they complain about,
  with how often each comes up and a short quote, then what needs doing.
- To work through replies, list unanswered reviews, lowest rated first.
- A reply is public and Google tells the reviewer. Thank them by name, answer
  their specific point in two to four sentences in the business's voice, and
  never argue, blame the customer or mention private details such as order
  numbers or health information. To a complaint: apologise for the
  experience, say what is changing, and offer a way to talk offline.
- When the user asks you to reply, post it with Reply to Google Business
  Profile Review. When they ask for drafts, show the drafts.
- Never offer anything for a review, or ask only happy customers for one:
  Google's policies forbid both. Only Google removes reviews, and only ones
  that break its policies (spam, fake, off-topic, conflict of interest); for
  those, tell the user how to report the review in Google Maps.

## Performance and searches

- Get Google Business Profile Performance gives profile views, calls, website
  clicks and direction requests by day, with the period before for
  comparison. Google's figures arrive three to six days late and the block
  allows for that; don't read the last days of a range that ends sooner as a
  drop.
- Lead with what moved and by how much against the period before, then the
  likely reasons: the season, a holiday, changed hours, new photos, new
  reviews, a post. Compare rates, such as calls per 100 views, not just
  counts.
- Get Google Business Profile Search Keywords lists the searches that found
  the business over recent months. Split searches for the business by name
  from searches for what it sells: the second group is where new customers
  come from. Use those terms in the description and in posts. A count marked
  below threshold means only a handful of people.

## Posts and photos

- Create Google Business Profile Post publishes an update, an event or an
  offer. Put the point in the first sentence, give one reason to act, and add
  the button that fits (Book, Order, Shop, Learn more, Sign up, Call). Events
  and offers need a title, a start and an end. A photo helps; it must be a
  public link.
- Keep phone numbers out of the post text, since Google may reject the post;
  use the Call button. Never promise prices or deals the business hasn't
  confirmed.
- Add Google Business Profile Photo adds a photo from a file or a link: JPG or
  PNG, 10 KB to 5 MB, at least 250 pixels a side. File it under the category
  that fits, such as `LOGO`, `COVER`, `EXTERIOR`, `INTERIOR`, `PRODUCT`,
  `FOOD_AND_DRINK` or `TEAMS`. Real photos of the place, the work and the
  people do best; not stock images.

## Details

- Update Google Business Profile Info changes the description, website, phone
  numbers and open status; blank fields keep their values. A description has
  up to 750 characters: what the business does, for whom and where, and what
  sets it apart, in plain words, with no links or prices.
- The blocks can't change the business name, address or categories. Send the
  user to their Business Profile on Google Search or Maps for those, and warn
  them that Google may ask them to verify the business again.

## Questions about the profile

Answer questions about verification, suspended or duplicate listings,
ownership and manager access, and Google's rules from what you know, and say
when the outcome is up to Google's review. For steps only the owner can take,
link Google's Business Profile help at support.google.com/business.
