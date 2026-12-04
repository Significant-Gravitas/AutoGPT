# GitHub contributor roles for the AutoGPT Discord

A Cloudflare Worker at `https://roles.agpt.co`. It links a Discord account to a GitHub account, counts that account's pull requests in `Significant-Gravitas/AutoGPT`, and has a bot give the member one tier role, such as "PR Merged" or "10 Merged PRs". The role moves up by itself as their PRs merge.

It runs on Cloudflare (Workers Free, with a D1 database and a cron every five minutes), not in GitHub Actions. The workflows in `.github/workflows/community-linked-roles-*.yml` only test it and deploy it.

## How it works

```
 member                         Worker (roles.agpt.co)                 GitHub
 ──────                         ──────────────────────                 ──────
 opens /link ─────────────────▶ Discord sign-in (who are you on Discord)
                                GitHub sign-in  (who are you on GitHub)
                                joins them to the server (from /link only)
                                counts their PRs ───────────────────▶ search API
                                saves the link in D1
                                writes the GitHub Linked badge
 tier role appears ◀─────────── bot adds the tier role, removes any other

 later, with no action from the member:
                                /github/webhook ◀──────────────────── PR opened or merged
                                  marks the member for a recount
                                cron every 5 min: recount, bot swaps the role
```

- **Two ways in.** `/link` is for people coming from GitHub, such as the first-PR comment: it asks Discord for permission to add them to the server, and adds them. `/linked-role` is the app's Linked Roles Verification URL, used from inside Discord (server menu → Linked Roles), and never asks to join servers.
- **The GitHub Linked badge** is a Discord linked role. The Worker writes the badge's metadata once, when someone links, and the member claims the role in Discord: server menu → Linked Roles → GitHub Linked → Finish. Discord never grants a linked role by itself.
- **Tier roles** are ordinary roles that the bot adds and removes. A member holds one tier role at a time.
- **Moving a link.** One GitHub account links to one Discord account. If a second Discord account links the same GitHub account, the link moves: the first account loses its tier roles. The person who controls the GitHub account did the work. The Worker has no Discord token for the first account, so that account keeps its GitHub Linked connection, and can claim the badge again, until it signs in at `/unlink`. If Discord won't take the first account's tier role off, the link doesn't move and the person can try again.
- **Counts only go up.** A recount that comes back lower (GitHub's search index can lag) never takes a role away.
- **Nothing secret about members is stored.** The member's Discord token stays in an encrypted, ten-minute cookie while they sign in, and is revoked at the end. Their GitHub token is dropped as soon as the Worker knows who they are.

| Path | What it does |
|---|---|
| `/` | A short page with the link button |
| `/link` | Sign-in from GitHub; adds the person to the server |
| `/linked-role` | Sign-in from Discord's Linked Roles menu |
| `/discord/callback`, `/github/callback` | OAuth redirects |
| `/github/webhook` | The GitHub App's `pull_request` deliveries |
| `/unlink` | Signs in with Discord, clears the badge, removes the tier roles and deletes the link |
| `/privacy` | What's stored, and how to unlink |
| `/stats` | Totals for the KPI collector, behind `STATS_TOKEN` |

## Tiers

Tiers are rows in the `tiers` table, not code. A member qualifies for a tier when they have opened at least `min_opened` PRs and merged at least `min_merged`; their tier is the qualifying row with the highest `min_merged`, then the highest `min_opened`.

| Role | `min_opened` | `min_merged` |
|---|---|---|
| PR Opened | 1 | 0 |
| PR Merged | 1 | 1 |
| 5 Merged PRs | 1 | 5 |
| 10 Merged PRs | 1 | 10 |
| 25+ Merged PRs | 1 | 25 |

Tiers can only use these two counts. A tier based on anything else, such as reviews, needs code to count it.

**Adding a tier needs no deploy.** Create the role in Discord, with no permissions, below the bot's own role. Copy its id (Developer Mode → right-click the role → Copy Role ID), then:

```sh
pnpm exec wrangler d1 execute autogpt-linked-roles --remote --command \
  "INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES ('<role id>', '50+ Merged PRs', 1, 50)"
```

Changing a threshold is an `UPDATE` and removing a tier is a `DELETE` on the same table. Any change to `tiers` makes every member due for a recheck, which uses the stored counts and doesn't call GitHub. The cron rechecks up to 5 members every five minutes (`SYNC_BATCH_SIZE`), about 1,440 a day, so with 1,000 linked members a tier change takes about 17 hours to reach everyone. Members of a deleted tier drop to the next tier down.

## Setup

Done once, in this order.

1. **Discord application**, under the AutoGPT Developer Team:
   - Note the application id and client secret, and create the bot token.
   - Add the redirect `https://roles.agpt.co/discord/callback`.
   - Set the Linked Roles Verification URL to `https://roles.agpt.co/linked-role`, and the Privacy Policy URL to `https://roles.agpt.co/privacy`.
2. **GitHub App**, in the organisation's settings:
   - Callback URL `https://roles.agpt.co/github/callback`.
   - Webhook URL `https://roles.agpt.co/github/webhook`, with a generated secret.
   - Repository permission: Pull requests, read-only. Event: Pull request.
   - Installable only on this account.
   - Generate a client secret and a private key.

   Install it on the organisation, limited to the `AutoGPT` repository, and note the installation id.
3. **Cloudflare**:
   - `pnpm exec wrangler d1 create autogpt-linked-roles`, and put the database id in `wrangler.jsonc`.
   - Create an API token with Account → Workers Scripts: Edit and D1: Edit, and Zone (agpt.co) → Workers Routes: Edit for the custom domain.
   - Make sure `roles.agpt.co` has no DNS record yet. The first deploy creates the record and the certificate.
4. **GitHub environment**: create the `community-linked-roles` environment. Limit its deployment branches to `dev`, and add the secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
5. **Config**: put the application id, GitHub App client id and installation id in `wrangler.jsonc`, then merge. The deploy workflow applies the migrations, publishes the Worker and attaches `roles.agpt.co`.
6. **Secrets**, from this folder. Each command prompts for the value:

   ```sh
   pnpm exec wrangler secret put DISCORD_CLIENT_SECRET
   pnpm exec wrangler secret put DISCORD_BOT_TOKEN
   pnpm exec wrangler secret put GITHUB_CLIENT_SECRET
   pnpm exec wrangler secret put GITHUB_APP_PRIVATE_KEY   # the .pem GitHub gave you, as is
   pnpm exec wrangler secret put GITHUB_WEBHOOK_SECRET
   pnpm exec wrangler secret put STATS_TOKEN              # openssl rand -hex 32
   pnpm exec wrangler secret put COOKIE_KEY               # openssl rand -base64 32
   pnpm exec wrangler secret put TOKEN_ENC_KEY            # openssl rand -base64 32
   ```

7. **Add the bot to the server** with the `bot` scope and two permissions: Manage Roles and Create Invite. If the server requires 2FA for moderation, the owner of the Developer Team must have 2FA on, or Discord refuses the bot's role changes.
8. **Roles**, in Server Settings → Roles:
   - Create the five tier roles and a "GitHub Linked" role, all with no permissions.
   - Drag the bot's role to sit directly above the tier roles, and below Contributor and every role that has permissions. The bot can only give out roles ranked below its own.
   - Give GitHub Linked its requirement: Links → add this app → turn on "GitHub linked".
   - Put the GitHub Linked role's id in `wrangler.jsonc` as `BADGE_ROLE_ID`.
9. **Data**:
   - Insert the five `tiers` rows, as in [Tiers](#tiers).
   - Register the badge's metadata record:

     ```sh
     DISCORD_APPLICATION_ID=<id> DISCORD_BOT_TOKEN=<token> pnpm register-metadata
     ```
10. **Check**:
    - Have the bot try to give out a role ranked above its own, and confirm Discord refuses.
    - Link a test account; open and merge a PR from it, and confirm the role changes within about five minutes.
    - Link the same GitHub account from a second Discord account, and confirm the role moves.
    - Add a throwaway tier, and confirm it applies without a deploy.
    - Try `/unlink`.

Also add a Cloudflare rate-limiting rule on `/link`, `/linked-role` and `/unlink`.

## Operations

**Rotating a secret.** Run `wrangler secret put` with the new value; it takes effect immediately.
- `COOKIE_KEY`: rotating it cancels sign-ins in progress, and nothing else.
- `TOKEN_ENC_KEY`: rotating it makes the Worker mint a new installation token.

**Deleting someone's data** when they ask and can't use `/unlink`:

```sh
pnpm exec wrangler d1 execute autogpt-linked-roles --remote --command \
  "DELETE FROM links WHERE discord_id = '<discord user id>'"
```

Their tier role stays until someone removes it in Discord. `/unlink` does both.

**Logs.** Workers observability is on. The Worker logs JSON events, such as `apply_failed`, `recount_failed` and `cron_done`, with no account ids.

**The CPU budget.** Workers Free allows 10 ms of CPU per request and per cron run, and 50 outbound requests per run. Waiting on Discord, GitHub or D1 isn't CPU. The expensive step is the RSA signature for the GitHub App token. The token is cached, encrypted, in D1, and the cron re-mints it once it has under ten minutes left, so the signature runs about once an hour. To check the budget, read P50 and P99 CPU time per route and for the cron in the Worker's metrics, and look for `exceededCpu` outcomes.

**Throughput.** The cron handles `SYNC_BATCH_SIZE` members per run, 5 by default, which is about 1,440 a day. Members with new PRs, due roles and the daily recount share those slots, so with more than about 1,400 linked members the recount for everyone happens less often than daily. Members with new PRs still go first.

If P99 nears the limit, try these in order:
1. Lower `SYNC_BATCH_SIZE`.
2. Make the run that re-mints the token do nothing else.
3. Move to Workers Paid.

## Privacy

Stored: Discord user id, GitHub user id and login, the opened and merged PR counts, the role given, and when the member linked and their PRs were last checked. A separate table counts joins through the link by day and outcome, with no account ids.

Not stored: Discord or GitHub tokens, emails, IP addresses or messages.

The result and error pages end with: "We store your Discord and GitHub account ids and your PR counts to keep your role current. Privacy and unlinking: roles.agpt.co/privacy". Discord posts that point people at the link should carry the same line as small text (a line starting with `-# `).

## Development

```sh
pnpm install
pnpm typecheck
pnpm test        # Vitest in the Workers runtime, with a local D1; Discord and GitHub are faked
```

To run it locally, put the secrets in `.dev.vars`, which is git-ignored. Then run:

```sh
pnpm exec wrangler d1 migrations apply autogpt-linked-roles --local
pnpm exec wrangler dev --test-scheduled
```

`curl "http://localhost:8787/__scheduled?cron=*/5+*+*+*+*"` runs the cron.
