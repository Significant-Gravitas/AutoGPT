# GitHub contributor roles for the AutoGPT Discord

A Cloudflare Worker at `https://roles.agpt.co`. It links a Discord account to a GitHub account, counts that account's pull requests in `Significant-Gravitas/AutoGPT`, and has a bot give the member one tier role, such as "PR Merged" or "10 Merged PRs". The role moves up by itself as their PRs merge. Beside it, the bot gives any extra role the member's counts earn, such as Contributor at 5 merged PRs, and that role stays as they move up.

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
- **Tier roles** are ordinary roles that the bot adds and removes. A member holds one tier role at a time, plus any extra roles they have earned, such as Contributor.
- **Extra roles** are only ever taken off when the bot gave them. A member who already held one keeps it, and one a moderator takes off stays off. See [Extra roles](#extra-roles).
- **Moving a link.** One GitHub account links to one Discord account. If a second Discord account links the same GitHub account, the link moves: the first account loses its tier roles and the extra roles the bot gave it. The person who controls the GitHub account did the work. The Worker has no Discord token for the first account, so that account keeps its GitHub Linked connection, and can claim the badge again, until it signs in at `/unlink`. If Discord won't take the first account's tier role off, the link doesn't move and the person can try again.
- **Counts only go up.** A recount that comes back lower (GitHub's search index can lag) never takes a role away.
- **Nothing secret about members is stored.** The member's Discord token stays in an encrypted, ten-minute cookie while they sign in. When the sign-in ends, the Worker asks Discord to revoke it; if that fails, or the member stops partway, it stays valid until Discord expires it. Once the Worker knows who they are, it asks GitHub to revoke their GitHub token; if that fails, the token stays valid until it expires, eight hours after sign-in, since the setup keeps the GitHub App's user tokens expiring.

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
| `/link-state` | `POST {"github_id": <id>}` answers `{"linked": true}` or `{"linked": false}`, for the workflow that comments when a contributor reaches five merged PRs. Behind `LINK_STATE_TOKEN` |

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

## Extra roles

Extra roles are rows in the `extra_roles` table, with the same two thresholds as tiers. A member holds every extra role their counts earn, beside their one tier role, and keeps it as they move up the tiers. An extra role needs at least one merged PR, and a role can't be both a tier and an extra role; the database refuses either.

| Role | `min_opened` | `min_merged` |
|---|---|---|
| Contributor | 1 | 5 |

```sh
pnpm exec wrangler d1 execute autogpt-linked-roles --remote --command \
  "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('<role id>', 'Contributor', 1, 5)"
```

The rules, per member and role:

- **Earned and not held:** the bot adds it, and records that it did.
- **Earned and already held:** recorded as given by hand. The bot never removes it.
- **Taken off by a person:** it stays off for the life of the link, whoever gave it, even if the member stops earning it and earns it again. Linking a different GitHub account starts a new link.
- **The member left the server and came back:** Discord takes every role away, so the bot gives it back, even one a person had taken off.
- **No longer earned,** because the row was deleted or its threshold raised: the bot takes off the copies it gave, and leaves the rest.
- **Discord refuses it,** for instance because the role sits above the bot's: the bot logs `extra_role_refused`, still sets the tier role, and tries again at the member's next recheck rather than every five minutes. A refused tier role is handled the same way, logged as `tier_role_refused`.

Unlinking, and moving a link to another Discord account, take off the copies the bot gave.

The comment workflow `.github/workflows/community-pr-contributor-role.yml` holds its own copy of the threshold, 5. Change both together.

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
   - Keep **Expire user authorization tokens** on, so a sign-in token the Worker fails to revoke still lapses after eight hours.
   - Generate a client secret and a private key.

   Install it on the organisation, limited to the `AutoGPT` repository, and note the installation id.
3. **Cloudflare**:
   - `pnpm exec wrangler d1 create autogpt-linked-roles`, and put the database id in `wrangler.jsonc`.
   - Create an API token with Account → Workers Scripts: Edit and D1: Edit, and Zone (agpt.co) → Workers Routes: Edit for the custom domain.
   - Make sure `roles.agpt.co` has no DNS record yet. The first deploy creates the record and the certificate.
4. **GitHub environment**: create the `community-linked-roles` environment. Limit its deployment branches to `dev`, and add the secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
5. **Config**: put the application id, GitHub App client id and installation id in `wrangler.jsonc`. Set the repository variable `LINKED_ROLES_DEPLOY` to `on`, then merge. The deploy workflow does nothing until that variable is `on`. Then it applies the migrations, publishes the Worker and attaches `roles.agpt.co`. It refuses to run while any of those ids, or the database id, is still a placeholder.
6. **Secrets**, from this folder. Each command prompts for the value:

   ```sh
   pnpm exec wrangler secret put DISCORD_CLIENT_SECRET
   pnpm exec wrangler secret put DISCORD_BOT_TOKEN
   pnpm exec wrangler secret put GITHUB_CLIENT_SECRET
   pnpm exec wrangler secret put GITHUB_APP_PRIVATE_KEY   # the .pem GitHub gave you, as is
   pnpm exec wrangler secret put GITHUB_WEBHOOK_SECRET
   pnpm exec wrangler secret put STATS_TOKEN              # openssl rand -hex 32
   pnpm exec wrangler secret put LINK_STATE_TOKEN         # openssl rand -hex 32, also the repo's Actions secret ROLES_LINK_STATE_TOKEN
   pnpm exec wrangler secret put COOKIE_KEY               # openssl rand -base64 32
   pnpm exec wrangler secret put TOKEN_ENC_KEY            # openssl rand -base64 32
   ```

7. **Add the bot to the server** with the `bot` scope and two permissions: Manage Roles and Create Invite. If the server requires 2FA for moderation, the owner of the Developer Team must have 2FA on, or Discord refuses the bot's role changes.
8. **Roles**, in Server Settings → Roles:
   - First move above Contributor any role ranked below it that has permissions or hides channels, and that no bot ranked below Contributor hands out. Move only roles with no colour, icon or separate place in the member list, so nobody's name changes.
   - Then drag the bot's role to sit directly above Contributor. The bot can give, take and edit every role ranked below its own, so keep that list short.
   - Create the five tier roles directly under Contributor, and a "GitHub Linked" role, all with no permissions, no colour and not shown separately.
   - Register the badge's metadata record. Discord lists "GitHub linked" as a requirement only once it exists:

     ```sh
     DISCORD_APPLICATION_ID=<id> DISCORD_BOT_TOKEN=<token> pnpm register-metadata
     ```
   - Give GitHub Linked its requirement: Links → add this app → turn on "GitHub linked".
   - Put the GitHub Linked role's id in `wrangler.jsonc` as `BADGE_ROLE_ID`, merge that change to `dev`, and wait for the deploy workflow to finish. Until it's deployed, a move doesn't take the badge off the old account.
9. **Data**: insert the five `tiers` rows, as in [Tiers](#tiers), and the Contributor row, as in [Extra roles](#extra-roles).
10. **Check**:
    - Have the bot try to give out a role ranked above its own, and confirm Discord refuses.
    - Link a test account; open and merge a PR from it, and confirm the role changes within about five minutes.
    - Link the same GitHub account from a second Discord account, and confirm the role moves.
    - Add a throwaway tier, and confirm it applies without a deploy.
    - Link a test account with 5 merged PRs, and confirm it gets 5 Merged PRs and Contributor within about five minutes.
    - Give a test account Contributor by hand, then link and unlink it, and confirm it keeps the role.
    - Unlink an account the bot gave Contributor, and confirm the role comes off.
    - Take a bot-given Contributor off by hand, and confirm it stays off.
    - `curl -X POST -H "Authorization: Bearer <token>" -d '{"github_id": <id>}' https://roles.agpt.co/link-state` answers `true` for the test account, `false` for another id, and 401 without the token.
    - Try `/unlink`.

Also add a Cloudflare rate-limiting rule on `/link`, `/linked-role`, `/unlink` and `/link-state`.

## Operations

**Rotating a secret.** Run `wrangler secret put` with the new value; it takes effect immediately.
- `COOKIE_KEY`: rotating it cancels sign-ins in progress, and nothing else. Their cookies can't be read after that, so the Worker can't ask Discord to revoke the Discord tokens in them; those stay valid until Discord expires them.
- `TOKEN_ENC_KEY`: rotating it makes the Worker mint a new installation token.

**Deleting someone's data** when they ask and can't use `/unlink`:

```sh
pnpm exec wrangler d1 execute autogpt-linked-roles --remote --command \
  "DELETE FROM links WHERE discord_id = '<discord user id>'"
```

Their roles stay until someone removes them in Discord. `/unlink` does both.

**Logs.** Workers observability is on. The Worker logs JSON events, such as `apply_failed`, `recount_failed` and `cron_done`, with no account ids.

**The CPU budget.** Workers Free allows 10 ms of CPU per request and per cron run, and 50 outbound requests per run. Waiting on Discord, GitHub or D1 isn't CPU. The expensive step is the RSA signature for the GitHub App token. The token is cached, encrypted, in D1, and the cron re-mints it once it has under ten minutes left, so the signature runs about once an hour. To check the budget, read P50 and P99 CPU time per route and for the cron in the Worker's metrics, and look for `exceededCpu` outcomes.

**Throughput.** The cron handles `SYNC_BATCH_SIZE` members per run, 5 by default, which is about 1,440 a day. Members with new PRs, due roles and the daily recount share those slots, so with more than about 1,400 linked members the recount for everyone happens less often than daily. Members with new PRs still go first. Members who aren't in the server, or haven't accepted its rules, are left out of the daily recount; a PR still recounts them.

If P99 nears the limit, try these in order:
1. Lower `SYNC_BATCH_SIZE`.
2. Make the run that re-mints the token do nothing else.
3. Move to Workers Paid.

## Privacy

Stored: Discord user id, GitHub user id and login, the opened and merged PR counts, the roles given or seen already held and when, and when the member linked and their PRs were last checked. If the Worker finds the member isn't in the server, or hasn't accepted its rules, also when it first saw that, kept until it next sets their roles or they sign in again. A separate table counts joins through the link by day and outcome, with no account ids.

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

The pages' fonts and logo are static files in `public/`, served from the Worker's own origin without running it. The fonts are Geist and Poppins, Latin subsets from Fontsource, under the SIL Open Font License; their license files are beside them.
