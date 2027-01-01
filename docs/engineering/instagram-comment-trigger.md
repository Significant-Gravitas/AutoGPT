# Instagram comment trigger: what it needs

The Instagram blocks (`backend/blocks/instagram/`) read comments when a workflow asks for them. There is no block that starts a workflow when a comment arrives. This note says why, and what to build for one. Ticket: SECRT-4431.

## Why it doesn't fit today's webhooks

Every webhook on the platform has its own address, `POST /api/integrations/{provider}/webhooks/{webhook_id}/ingress`, which the provider is told when the webhook is registered. The ID in the address says whose webhook it is.

[Meta's webhooks](https://developers.facebook.com/documentation/instagram-platform/webhooks/setup) work the other way round. A Meta app has one callback URL and one verify token, typed into the App Dashboard. Every account that connected through the app reports to that URL, and the account's ID is inside the payload. So:

- There is no `webhook_id` in the address to look up.
- Meta checks the address with a `GET`, and the ingress route takes only `POST`.
- The signature is made with the app's secret, not with one per webhook.
- One delivery can hold events for several accounts, up to 1,000 in all. The ingress handles one event for one webhook.

A per-webhook URL with a `BlockManualWebhookConfig` would work only for somebody who runs their own Meta app, so it was left out.

## What to build

1. **A route for the whole app**, for example `/api/integrations/instagram/ingress`.
   - `GET`: when `hub.mode` is `subscribe` and `hub.verify_token` equals a new `INSTAGRAM_WEBHOOK_VERIFY_TOKEN` setting (compare with `hmac.compare_digest`), answer with `hub.challenge` as plain text. Otherwise answer 403, also when the setting is blank.
   - `POST`: check `X-Hub-Signature-256`, which is `sha256=` and the HMAC-SHA256 of the raw body, before parsing anything. The key is the Meta app's secret, `INSTAGRAM_CLIENT_SECRET`.
2. **A lookup from account to webhooks.** `entry[].id` is the account's ID, which each connection keeps in its metadata under `accounts`, a list, as one connection can cover several. Store it as the webhook's `resource`, and find every Instagram webhook with that `resource`. Several people or organizations can have connected the same account.
3. **One run per comment.** Split the batch, then hand each event to the same code the current route uses, so that the banned-owner, paywall and tenancy checks still apply.
4. **No repeats.** Meta retries a failed delivery for up to 36 hours and may send duplicates. Remember each comment's ID per webhook, and answer 200 before starting any run.
5. **A webhook manager.** Register with `POST /{account ID}/subscribed_apps?subscribed_fields=comments`, once for each account, and unsubscribe with `DELETE` only when no other webhook uses that account.
6. **No loops.** Skip comments the account wrote itself: a workflow that answers in public would otherwise set itself off.

Meta also asks for a Live app, Advanced Access for `instagram_manage_comments`, and a public account.

## Direct messages need the same work

There is also no block that sends a direct message to somebody who answered a private reply. One was built and taken out again (pull request #18822), because Instagram refused it in a live test on 2026-12-30: `(#10) This message is sent outside of allowed window`, subcode 2534022, minutes after the person had written.

The conversations endpoint showed that message, from the same Instagram-scoped ID. The app was not subscribed to the account's `messages`, so the likely cause, not proven, is that Meta opens the window only for an app that is. Subscribing afterwards did not open it for the message that was already there. To add the block:

1. Subscribe the account with `subscribed_fields=messages`, have somebody send it a new message, and check that an answer goes through.
2. If it does, every connected account needs that subscription. Meta then sends the platform everything people write to those accounts, so decide first what is kept and what the user is told.

## Until then

Run a workflow on a schedule: Get Instagram Comments with `keywords`, `posted_after` and `limit` at 1,000, then Send Instagram Private Reply, then Reply to Instagram Comment. Two things keep people from being answered twice:

- Save the newest comment's time with Persist Information and use it as the next run's `posted_after`. Don't run the same period again with a higher limit: each run starts from the newest comment and gives the same ones again.
- Take the public reply's `comment_id` from Send Instagram Private Reply, not from Get Instagram Comments. Instagram takes one private reply per comment, so a comment picked up twice stops there with an error.

The saved time moves on even when a private reply fails, and the next run then leaves that comment out. Before saving the time, save the `comment_id` of each one that failed, for a retry or for somebody to answer by hand. Keep those whose error says to check Instagram apart: the message may have arrived, so look before trying again.

A run reaches the 1,000 newest comments and there is no cursor to go further, so check a busy post more often.
