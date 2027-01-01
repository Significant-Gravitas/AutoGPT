# Organization rollout

Organizations (team workspaces, the organization switcher and settings, sharing
and transfers) are off for every account until they are turned on for it.
Shared memory and shared chats stay off even then (see
[Left out of the rollout](#left-out-of-the-rollout)). One gate decides,
`org_collaboration_enabled` in `backend/api/features/orgs/rollout.py`, and
`GET /api/feature-flags` gives the browser the same answer as
`SHOW_ORG_SETTINGS`. It checks, in order:

1. **Installation override.** `FORCE_FLAG_SHOW_ORG_SETTINGS=true` or `false` on
   the backend decides for every account, and the web app follows it through
   `GET /api/feature-flags`, with nothing to rebuild. Leave it unset to decide
   per account. The frontend's `NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS` is
   for development and tests only: it shows or hides the organization screens
   without asking the backend, so with it on and the backend's gate off for an
   account, those screens show and their requests fail with a 403.
2. **An admin's grant.** **Admin → Team customers → No plan → Turn on without a
   plan** turns organizations on for one account, found by its sign-in email,
   with a reason that is kept as the grant's note. The Users page asks the same
   for the account being looked up. A buyer gets the grant with their plan.
   The account may then create team organizations. Each one it creates, or
   converts from its personal organization, is switched on
   (`OrganizationAccess`) and passes access on to its active members and to
   everyone with a pending invitation, whoever owns it later, so a customer's
   team can join without an admin turning each person on. Personal, archived and
   deleted organizations pass nothing on.
3. **The PostHog flag** `SHOW_ORG_SETTINGS`, for the internal cohort. An
   organization created by an account that has only the flag is not switched
   on: its members need the flag too.

Every grant and revoke writes an `AuditLog` row (`entityType` `OrgAccessGrant`,
actor = the admin). So does an admin turning on an account that a customer's setup
had given organizations (`org_access.confirm`), which makes the grant the admin's
(`OrgAccessGrant.fromSetup`). And so does every organization an admin's switch turns on
or off (`entityType` `OrganizationAccess`, with the organization's id). An
organization switched on as it is created records the grant's admin and the
account on its own row instead. Each account's answer is cached in Redis for up
to a minute. A switch reaches the account itself, and the active members of the
organizations it turned on or off, at once; their invitees within that minute.
A transfer of ownership changes nobody's answer.

## Testing or selling a team plan

A team plan is sold, not bought in the product: sales invoices the customer,
then an AutoGPT admin sets the plan up, in one step.

### Set up a customer

**Admin → Team customers → Set up a customer** (`/api/admin/org-customer-setups`)
takes the buyer's email, tier, seats, and optionally a last day, credits with
their payment reference, a note, an organization name and a text about the
company ([What a company says about itself](#what-a-company-says-about-itself)).
It works before or after the buyer signs up, and they never hold an organization without its plan:

- **Without a name,** they get organization access when they sign in, and the
  organization they create (or convert from their personal one) starts with its
  plan, seats and credits, in the same transaction. Until then onboarding and
  the paywall ask them to create it rather than to buy a personal plan
  (`team_plan_waiting` in `GET /api/orgs/default`). With payments off neither
  page shows, so they create it from the account menu. `team_plan_ready` in the
  same answer says that a plan waits to every account that may create an
  organization, also to one no paywall would stop: it has a plan of its own, or
  another organization's covers it. `team_plan_terms` gives them its tier,
  seats, last day and credits, never the note or the payment reference. This
  costs one read by an indexed column per call, and none for an account that may
  not create.
- **With a name,** the organization is made for them, ready the first time they
  sign in.
- **An account that created one team organization without a plan** gets
  everything on that one, when the form gives no name or that organization's.
  With another name, or when they created several, nothing is saved until the
  admin picks: one of theirs, or a new organization with the name given. The
  setup keeps that choice, the organization's id or the new one's name, and is
  checked against it when it is applied: if the organization has a plan by then
  or isn't theirs, or they have one of the new one's name, it waits for an admin
  and never goes on another. One with neither goes on the only organization they
  created that has no plan, or on the one they create; with several, an admin
  chooses. A sign-in, an admin's save, the list and the creation of an
  organization all ask the same function (`customer_setup_destination.place_of`).
- **Any other organization they own is never touched:** one with a plan, ended
  or canceled ones included, or one that someone else created and handed over.
  The form refuses and points to that organization's record, unless it names a
  new one.

What isn't applied yet waits in `OrgCustomerSetup`, one row per address, listed
on the page with what it waits for. An admin can change or cancel it; canceling
takes back the access it gave, unless an admin has turned organizations on for
the account since, and turns off the team organizations they own that got it
through the account and have no plan (one switched on by itself stays on), so nobody can create or use an organization that has no plan. Applying or canceling deletes the row, so a setup applies once and no
address is kept after it. The applying code locks the account, then the row
(`backend/data/org_customer_setup.py`), then the organization's plan, which
setting a plan by hand locks too: one set meanwhile stays, and the setup waits.

- **Proof of the address.** A setup applies only to the address an account
  signs in with and has proved is its own, the rule for an invitation that makes
  someone an admin or a billing manager (`backend/data/proven_email.py`): a
  verified auth identity, which a Google sign-up gets too. An installation that
  doesn't verify email (`AUTH_REQUIRE_EMAIL_VERIFICATION=false`) shows a
  password sign-up as "Email not verified" and gives it nothing. An
  admin cancels the setup there and uses the steps below on the account.
- **An account that exists already.** When the email belongs to an account,
  whatever it signs in with, the form shows when it was created and last signed
  in, and nothing is saved until the admin confirms it is the customer's
  (`confirmed_account_id`): saved, the plan and the credits are theirs at once.
  Changing a waiting setup, or giving it again, asks the same, also about an
  account that claimed it. If another account has the address by the time it is
  saved, nothing is, and the admin is asked again. A buyer who signs up or signs
  in later is asked nothing: they have to prove the address.
- **Moving it to another address** (`customer_setup_move.py`) is one write, so one
  address or the other always has it. What was sold goes along; an organization
  chosen for the address before doesn't. The new address's account is asked about
  and refused as in a new setup, with nothing changed until then. The account
  before loses the access the setup gave it, as when it is canceled. The audit row
  names both accounts by id, never an address. A stop is about the account it was
  made for. A move to another open account ends it. It stays when nobody had claimed
  the setup, so that nothing says whom it was for, and for an account that is closed
  or banned. An address without an account takes the setup without it: staff chose the
  address and can stop whoever proves it.
- **A payment reference adds its credits once,** whichever organization they are
  for. Saving a setup with one that an organization's credits or another waiting
  setup has is refused, saying where it is; so is adding it by hand to a second
  organization, or while a setup waits with it (change or cancel that one first).
  Capitals, spaces and unseen characters make no difference; it is kept and shown
  as typed.
- **When it is applied.** `POST /api/auth/user`, which every sign-in calls once
  the account and its personal organization exist. A failure there is logged,
  leaves the setup whole and never fails the sign-in; the next sign-in tries
  again. Saving or changing a setup also tries at once.
- **A last day that passed while it waited** gives nothing, at sign-in and to an
  organization they create or convert: the page says so, and an admin changes it
  or cancels. It passes when the plan itself would stop counting, so
  `ORG_PLAN_GRACE_DAYS` applies.
- **A name they came to use meanwhile,** for an organization the setup can't go
  on, leaves it waiting: the page says so, and an admin gives another name or
  cancels.
- **Taking access back wins.** Turning organizations off for the account stops
  its waiting setup, claimed or not. Turning them on by hand doesn't start it
  again; saving the setup again does, and gives the access back. A setup saved
  for an address the account hasn't verified isn't the account's, so it goes on
  waiting: the page and the answer (`setup_keeps_waiting`) say so, and an admin
  who means to stop it cancels it.
- **Once claimed, it stays theirs.** A setup claimed at a sign-in belongs to that
  account, also if its address changes or loses its proof later. The proof
  decides who may take a setup, not who keeps it.
- **Creating it from "Your team plan is ready"** either starts the plan or
  creates nothing, and says so (`for_team_plan` in `POST /api/orgs`). A page
  that sends `team_plan_version`, the version of the terms it showed, starts the
  plan on those only: one that staff changed meanwhile is refused
  (`team_plan_changed`). Without it, the plan starts on the terms it has by then.
  A creation
  that rests on an admin's grant asks for the grant again as it is written.
- **During a rollout, save no setup until every server runs this version.** An
  older one doesn't know the table: it would erase an account without its setup,
  or give access by hand that canceling the setup then takes back. Before going
  back to an older version, cancel the setups that wait.
- **An account being erased takes no setup.** Saving one holds the account's
  lock, as its erasure does: it is refused once the erasure has begun, and one
  saved before goes with the account.
- **A closed or banned account** gets nothing, and the page says so. Erasing a
  closed account deletes a setup it claimed or whose address it proved.
- **With organizations forced off** (`FORCE_FLAG_SHOW_ORG_SETTINGS=false`),
  setups wait.
- **The text about the company** becomes the organization's when the setup goes
  on it, unless the organization has one. A buyer who creates it from "Your team
  plan is ready" finds it filled in, and what they send, an empty text included,
  is what is kept.
- **Personal details.** The note is kept with the organization's plan, and the
  payment reference with its credits, as long as the organization is, so keep names
  and addresses out of them. The setup's own audit entries hold only what was
  sold and whether a note and a text about the company were given.

### By hand

For an account that needs something else, such as access without a plan or a
change to a running plan:

1. Turn organizations on for the buyer's account on **Admin → Team customers**,
   under **No plan → Turn on without a plan**, with a reason such as the invoice.
   Only an account with its own grant (or the installation override forced on, or
   the PostHog flag for that account) can create a team organization or convert
   its personal one. Access inherited through someone else's organization lets an
   invitee join, not start one;
   `GET /api/orgs/default` says which with `can_create_organization`.
2. The buyer creates the team organization.
3. Find it on the same page: choose **All** and type the buyer's whole address
   in the search box
   (`GET /api/admin/org-plans/orgs?email=<buyer>`), and set its plan in its record
   with **More → Set only a plan…** (`PUT /api/admin/org-plans/orgs/{org_id}`):
   `tier` (BASIC, PRO, MAX, BUSINESS or ENTERPRISE), `seats`, `ends_at`
   (optional), `status` (`active` or `canceled`) and a `note`.
4. Add the credits the invoice bought with **Add credits** in the record
   (`POST /api/admin/org-plans/orgs/{org_id}/credits`: `amount`, `reference`,
   `note`). The reference, such as the invoice number, makes it safe to repeat:
   sending the same reference again adds nothing and answers `granted: false`.
   Runs in the organization spend its wallet, not the members' own.
5. The buyer invites the team.

The buyer may later hand the organization to a colleague (**Transfer
ownership** in its settings) without an admin; everyone in it keeps access.

### What the plan decides

One check decides whether someone may use paid features, and at which tier:
`backend/data/entitlement.py`. Every paywalled route
(`Depends(enforce_payment_paywall)`, which reads the verified request context),
every background job and every Otto tool passes it the organization the work
runs in. `backend/data/entitlement_architecture_test.py` fails when code calls
the per-user checks in `backend/copilot/rate_limit.py` directly.

- **Personal organization, or no organization known:** the user's own plan, as
  before, trials included.
- **Team organization:** the organization's plan and an active membership. The
  plan counts while its status is `active` and `ends_at` has not passed. Members'
  own plans don't count there, so an owner with personal Pro is refused in their
  team organization until it has a plan, and the refusal asks for the
  organization's plan rather than a personal upgrade.
- **The Advanced model** follows the same split, read from the chat's own
  organization (`backend/util/entitlements.py`): a team's plan gives it from Max
  up while the plan counts, and a member's own plan doesn't.
  Their own ChatGPT connection goes by their own plan in a team too. With payments
  off, a team no plan counts for goes by each member's own. A message queued on
  Advanced whose team moves to a plan without it goes back to the member, with the
  reason in the chat; one held by an ended plan waits for the renewal.
- **To sell Advanced apart from the tier,** set `{"advanced_model_tier": true}` (or
  `false` to withhold it) in the organization's `OrganizationSubscription.entitlements`:
  it beats the tier while the plan counts, plan changes keep it, and there is no
  admin control for it yet. Written straight into the database, it can take up to a
  minute to apply, as servers cache the plan: clear that cache (`forget_org_plan`),
  or wait a minute and check, before calling the change live.
- With `ENABLE_PLATFORM_PAYMENT` off (self-hosted), nobody is refused and seats
  aren't counted.

### When the plan ends

The organization never disappears, and nothing in it is removed
(`backend/data/org_plan_status.py`):

- **From 14 days before the end date,** its owners, admins and billing managers
  see a banner in the organization: "Acme's plan ends on Jan 15. Contact us to
  renew." Members don't see that banner, but
  `GET /api/orgs/{org_id}/plan-status` tells every member the last day from then
  on (`state` is `ending`, with `ends_at`).
- **At the end date, plus the grace days,** it turns read-only. The grace days
  are one installation setting, `ORG_PLAN_GRACE_DAYS` (0 by default). During
  them everyone keeps full access under a banner: "The plan ended on Jan 15.
  Full access until Jan 22."
- **Read-only:** everything stays visible, so workflows, chats, files and past
  results still open. Runs, Otto turns (on any AI connection, onboarding interview
  turns included) and scheduled runs are refused with the `org_plan_ended`
  message, which ends "Contact AutoGPT to renew it." for owners, admins and
  billing managers and "Ask its owner to renew it." for everyone else. In
  the app (chats and the routes behind its paywall), an active member who
  can't renew it is told the owner's display name instead, as the banner
  names them; a refusal never shows an email. The External API, MCP tools
  and background runs name nobody, and logs record the refusal's reason and
  organization, not its words. Run,
  Simulate, Schedule, a schedule's Run now, Rerun and Otto's chat input are
  disabled with that reason, and everyone sees a banner; owners, admins and
  billing managers get a **Renew** action that emails sales. The builder shows
  the banner's notice above its toolbar (the warning, the grace days, then
  the reason, with Renew for those the banner offers it to); a run already
  going can still be stopped.
- **Each page asks about the organization its work runs in:** a workflow's
  views about the workflow's organization (a schedule's about the
  schedule's), a chat's about the chat's, and a new chat with an expert about
  the organization the expert was hired into, whichever organization is open
  in the app. Work with no organization is never read-only. One predicate,
  `OrgPlanSnapshot.ended_plan`, decides both the banner and the refusals; a
  plan that can't be read lets the work through, a workflow schedule's tick
  included (its run's own entitlement check reads the plan again). The chat
  entry points all ask through one helper, `admit_chat_turn`.
- **Schedules pause.** A workflow schedule skips each time before a run is
  created, so no failed runs pile up. A scheduled Otto chat skips without a
  note; a one-shot one, and a chat's "Send at reset" or "Resume at reset",
  checks again hourly instead of being dropped, for up to 90 days. Each check
  starts the job's outage retries over, and a renewal starts the 90 days
  over: a plan read as live, not one that couldn't be read. A held follow-up
  is recorded as created only once; its retries after a refused fire are
  recorded as before.
- **Renewal:** when an admin extends or replaces the plan, everything works
  again at once, with nothing for the organization to do: chat turns queued
  while it had ended start then, in the background of the admin's change,
  and held schedules within the hour. A plan change while that resume runs
  asks it for one more pass, so a turn the earlier pass refused still
  starts.
- Otto's usage limits and workspace storage use the plan's tier for each member:
  every seat gets that tier's whole allowance, nothing is pooled. Each person's
  usage counters are their own in every organization.

### What Billing shows

In a team organization, **Settings → Billing** shows the organization's plan
(`GET /api/orgs/{org_id}/plan`), never the person's own, and offers no personal
plan or upgrade. `backend/data/org_plan_details.py` decides who sees what:

- **Everyone:** the tier, whether the plan is in effect, has ended, was
  canceled or was never set up, their own usage, and who to ask for a change.
  With payments off, that no plan is needed.
- **Owners, admins and billing managers:** also the seats, how many are taken,
  and the last day, with a link that emails sales. This call tells members a
  date only once it has passed; from two weeks before it, `plan-status` tells
  them. The roles are those the live check
  reads, so someone demoted while their request waits gets a member's answer.

The page says only what the server refuses: without a plan, running workflows
and chatting on AutoGPT's models, but not a chat on the person's own AI
connection; once the plan has ended, everything.

The plan's note is staff's, so nobody in the organization sees it.

Its charges (`GET /api/credits/transactions`) are the ones the reader's role
covers (`backend/data/spend_view.py`). They can be narrowed to a team
(`team_id`, or `in_no_team` for the organization's own), to a person
(`initiated_by_user_id`) and from a first day (`from`). A filter only leaves
charges out of that list: a team or person the reader may not see gives an empty
one, as one that doesn't exist does. A run counts whole, by its last entry, so
its cost isn't cut at the first day, while `GET /api/orgs/{org_id}/spend` counts
each entry by its own time.

### Where the plan lives

`OrganizationSubscription`: `planTier`, `status`, and the `seats`, `endsAt` and
`note` columns (migration `20261104130000_org_plan_seats_and_end`). Every
process reads it through a shared cache for up to a minute; an admin's change,
and converting a personal organization, drop the cached copy at once.

### Seats and roles

- Active members plus pending invitations (unexpired, not accepted, declined or
  revoked) may not exceed the plan's seats. Both creating and accepting an
  invitation are checked, under the organization's membership lock. Without a
  plan that counts, the owner holds the only seat, so nobody can be invited.
- Invitations are rate-limited per organization: 60 creates and resends an
  hour, and 3 resends of one invitation an hour. Each create and resend emails
  the invitation's link, so the limits bound the emails too. Resending an
  expired invitation takes a seat again, since expiring gave its seat back.
- Only the owner makes someone an admin or billing manager, or takes that away,
  on a member or on an invitation. Admins still invite and remove plain members.
- The owner, admins and billing managers list who is invited, and to which
  teams, expired invitations included (`OrgAction.VIEW_INVITATIONS`). Inviting,
  sending an invitation again and taking it back stay with the owner and admins,
  and the list never carries an invitation's link or token.
- One invitation to an address is pending at a time; creating another is
  refused. The exception: the owner's invitation of a plain member revokes a
  pending one that makes the same address an admin or billing manager, and takes
  its place and its seat. Accepting such a role needs a proved address, so
  this lets someone who can't prove theirs join and be given the role after.

### Joining

- The invitation email links to `/org/invite/<token>` on `FRONTEND_BASE_URL`;
  the inviter also sees that same link, with a copy button, after creating or
  resending. The page works signed out: it sends the visitor through sign-up
  or sign-in and back to itself, then shows the organization with Accept and
  Decline. Accepting makes that organization the active one.
- Only the account whose email the invitation was sent to may accept or
  decline it, compared case-insensitively. Another account holding the link
  sees where it went only partly, whatever became of the invitation.
- An account that is signed in when it is invited can join at once: creating
  or resending an invitation drops the cached access answers of the accounts
  it reaches, and the join page and Accept ask the database again before a
  cached "no" stands.
- A refused answer to an invitation carries a `code` beside its sentence
  (`orgs/invitation_refusal.py`), so a page can say it in words of its own:
  `no_plan` when the organization's plan has ended or is missing, `no_free_seat`
  when its seats are taken, and one for each other reason. One that isn't found
  is a plain 404. Inviting without a free seat is refused with the same two.
- "My invitations" in organization settings accepts or declines by id
  (`/api/invitations/by-id/{id}/accept|decline`), so a lost email isn't the
  end of it. Without the link's token, the account must have proved its email
  address is its own (its sign-in is marked verified, and is for that address);
  until it has, its list (`GET /api/invitations/pending`) is empty. The list says
  who sent each one, as the email and its link do, and so does the answer to
  accepting one.

### Turning it off

- Setting `status` to `canceled`, or an `ends_at` in the past, refuses paid
  features to everyone in the organization at once. Memberships, data and the
  wallet are kept, and the organization stays visible: the plan decides paid
  features, the switch below decides who sees organizations.
- Turning an account off (**Admin → Users**, the tab **No plan**, or
  `DELETE /api/admin/org-access/users/{user_id}`) hides organizations for that
  account and switches off the team organizations it owns at that moment, for
  everyone whose only access came through them. Organizations it only belongs
  to, or has handed to someone else, stay on. Turning it back on switches the
  ones it owns then back on.
- Taking back a setup that reached the wrong account
  (`POST /api/admin/org-access/users/{user_id}/take-back` with the organization's
  id) turns the owner off in the same way, but only when nothing else needs it: they
  own no other team organization, no setup waits for them that can still be applied,
  and no admin turned them on by hand. Otherwise nothing changes and the answer says
  why (`kept_because`:
  `other_organization`, `setup_waiting`, `turned_on_by_admin`). It is decided under
  the account's lock, so an organization or a setup saved at the same moment counts.
  With `was_off` the account had no grant and nothing changes either: an organization
  that was turned on by itself stays on, and has its own switch (below).
  Whether an admin turned on by hand an account a setup had given it is recorded from
  2026-12-31 on; before that it counts as the setup's. While the release with
  that column deploys, a server from before it doesn't record it: staff don't turn
  organizations on by hand meanwhile, or do it again afterwards.
- To turn one organization off whoever owns it, for example after its buyer
  handed it to a colleague, search the list on **Admin → Team customers** for
  its name or for somebody's address in it, and choose **More → Turn
  organizations off** in its record
  (`DELETE /api/admin/org-access/orgs/{org_id}`; `PUT` turns it back on and
  `GET` reads it).
- A transfer of ownership changes nobody's access. The organization stays on
  for everyone in it; the old owner keeps their own grant and stays an admin;
  the new owner gets no grant, so they run the organization but can't create
  new ones.
- Memberships, invitations and organization data are kept throughout; turning
  access back on restores them.
- Background work in a team scope gets the answer requests there get
  (`background_start_allowed` in `backend/api/org_rollout.py`, the same gate and
  cache). A workflow schedule's firing, and a run a webhook trigger starts,
  start only for an owner who may use organizations, so a switch-off stops new
  starts within the minute an answer is cached. A refused schedule waits for its
  next tick, which asks again; a refused delivery is dropped, as one in a scope
  its owner has left is, and logged at warning. Each refusal is counted in
  `autogpt_background_starts_refused_total`, by what was starting and why:
  `off`, or `flag_unanswered` when PostHog gave no answer. Nothing alerts on it
  yet. Nothing is deleted, and work already running finishes, billed as usual:
  its writes are checked against membership, not the rollout. Otto turns that
  no request started, and turns started from a linked platform, don't ask yet.
- A personal organization has a single member and takes no invitations: it bills
  its owner only. Collaboration happens in a team organization.

Every plan change and credit grant writes an `AuditLog` row (`entityType`
`OrganizationSubscription` or `OrgCreditGrant`, actor = the admin).

## Routines of a team's expert

A routine of an expert that a team owns runs at its times, on the chat allowance of the
manager who is responsible for it. Nobody is there to ask, so a run only reads, and does
its reading in this order:

1. **The web.** It opens the addresses its instructions name, and those that a search or a
   page it opened gave it, exactly as they stood there. An account that itself searches,
   opens pages, looks things up or asks a model counts as the web, the platform's own
   included.
2. **The team's accounts,** those picked for the routine, and what the expert stored. From
   the first read on, the web is closed for the rest of the run, and with it the accounts
   that count as the web. The others can still be read, as often as the run likes.
3. **The last result.** The run asks for it, which closes the web as well. A result of a
   run that read no account is shown from the start.

Which side a service is on is one list, `backend/integrations/web_accounts.py`. A test
fails for a new one until it is on it. One that searches the web and also keeps things, such
as Exa, is on both: using it closes the web, and it closes with it.

They have no switch of their own. A routine can be switched on where organizations are on
and approvals are enforced for the manager.

**Order of deployment.** The database manager first, then the chat executors, the workflow
executors and the credential swap service, and the scheduler last: it starts the runs, and
an executor from before them doesn't know what a run may do. To go back, take the
scheduler first, and wait until the runs it queued and the workflows they started are done.

**What a team's expert needs from its managers** is on their Home page. The threshold after
which it waits for approval is a column of `Expert`, and the executors ask it through the
database manager, so that goes first here too. An older one goes by the platform's default.

## What a company says about itself

**Settings → Organization → About \<name\>** is one text of up to 2,000
characters, kept in `Organization.description`, without characters that show as
nothing, so what people read is what the model reads. The two that hold an emoji
or a word together (U+200D and U+200C) are kept for people, and the model gets the
text without them. The owner and admins write it (the permission that renames the
organization), and every member reads it there.
**Create organization** and **Set up a customer** have the same field. An empty
text clears it. Each change writes an `AuditLog` row
(`ORGANIZATION_ABOUT_CHANGED`) with who made it and the text's length before and
after, never the text. It follows the organizations gate above and has no flag of
its own. A personal organization has no such text: its settings don't show one,
no chat reads its description, and converting it drops that description, which
one person wrote for themselves. A customer setup that goes on the converted
organization still brings its text.

Otto, a person's own expert and a team's expert all get it in a chat of that
organization, as a `<company_context>` block (`backend/copilot/company_context.py`):

- **Where.** In front of the chat's first message, beside `<user_context>`, on
  both engines; never in the system prompt, which is the same for everyone. A
  hire's getting-started card doesn't get it, and the person's first own message
  after it does. It is read only for an active member of the chat's own
  organization.
- **An open chat** learns of a changed, removed or newly written text with the
  person's next message. Once an `ORGANIZATION_ABOUT_CHANGED` row is later than
  the chat's start (less a minute, for a save that was under way), the current text goes with each of its messages, or that there is none
  any more, also when it is the first text again. It isn't stored. Every new way
  to write the text has to write that row (`log_company_text`). Removing a text
  tells open chats not to use it; what they were told stays in their history. A
  chat that saw no change gets its text again when a compaction or a rebuilt
  history drops the message that has it.
- **The person's own answers.** Where there is a company text, the company name,
  industry and size the person gave are left out of `<user_context>`: they may be
  an earlier job's. Everything else they said still goes along. A team's expert
  gets nothing about the person either way.
- **A workflow's chat doesn't get it.** The prompt of an Otto block can come from
  outside the organization, and its answer goes where the workflow sends it. Such
  a chat, and each one it opens in turn, is marked `for_workflow`.
- **It is background.** The block says so, and `SHARED_TOOL_NOTES` tells the model
  how to read it. It is escaped, capped and quoted line by line. Its tag is one
  only the server writes, so a typed one is removed, and the chat never shows it.
  What approvals are judged by is what the person typed, without it.
- **During a deploy** a worker that meets an older database service, which can't
  answer for the text, starts the chat without it.

## Left out of the rollout

Shared memory and shared chats (adding people to a chat) stay off with
organizations on, whether the flag or an admin's grant turned them on. Their
routes (`api/features/orgs/memory_routes.py` and
`api/features/chat/participants.py`) aren't mounted, and `SHARED_MEMORY` in
`backend/copilot/graphiti/rollout.py` keeps the memory tools personal. Their
code stays. `api/request_path/closed_doors_test.py` keeps both closed. To open
one, mount its routes and delete its lines in that test, and for shared memory
turn `SHARED_MEMORY` on and bring back its public page,
`docs/platform/organizations/shared-memory.md`, from git history.

## Disabled behavior

Organization and team settings, switchers, badges, pickers, invitations, sharing,
received shared workflows, and cross-team Library browsing are hidden.
Organization and team management, grants, transfers, and shared-memory management
APIs are gated as well. Invitation acceptance checks the recipient.

The browser resolves the caller's own personal organization through
`GET /api/orgs/default` and selects its default team before mounting resource
screens. Remembered shared selections cannot be used as a fallback. Lookup
failures show a retry state.

Explicit organization/team headers, write-team overrides, and new shared
execution subscriptions cannot bypass the gate. API keys and OAuth tokens are
held to the personal organization whether or not the gate is open (see
[API keys and OAuth apps](#api-keys-and-oauth-apps)). Normal resource
authorization still runs first. Requested shared writes are rejected, not
silently redirected to personal storage: a run given an organization or team its
user isn't an active member of is refused (`add_graph_execution`), never moved
to the user's own.

Personal and expert memory remain available. Shared memory is excluded from
recall, storage, ingestion, tool arguments, and model instructions. Cleanup
handlers such as leaving, declining, and revoking remain authorized and usable
even though their collaboration UI is hidden. Personal bootstrap, migrations,
persisted execution scope, and authorization checks remain active. Requests in
the caller's own personal organization without a team act in its default team,
where its existing resources are; turning organizations off is not access
revocation.

## One slot for personal work

A personal organization keeps all of its rows in its default team. The web app
used to save some at the organization's org-home (`teamId` NULL), which reads
restricted to the default team then missed. Migration
`20261104140000_one_personal_team_slot` moves those rows to the default team,
and the trigger `a0_normalize_personal_team`, on every table with both tenant
columns, does the same to every later write that names no team. Code applies
the same rule where a scope is compared exactly: the request context (a
personal organization with no `X-Team-Id` acts in its default team), credential
scoping, the graph, library and store-submission lookups
(`backend/data/personal_scope.py`), and scheduled Otto turns saved at a
personal org-home before the move, which would otherwise find their chat
elsewhere and delete their schedule. Team organizations keep org-home as a
scope of its own. A test that builds a personal `RequestContext` by hand
should give it the default team too, as `rest_api.py`'s `_test_request_context`
does.

The migration leaves a row where it was, and reports it in a `NOTICE`, when its
owner is not an active member of the default team, or when moving it would
collide with a row already there. Prod has no such collisions: those keys were
unique per user until the branch's own migrations.

`backend/data/personal_slot_guard_test.py` fails when a table gains both
tenant columns without the trigger; add it there, or list the table in
`NOT_NORMALIZED` with the reason.

## API keys and OAuth apps

An API key or OAuth token acts in the organization it was issued in, in the
team it is pinned to or at the organization's home
(`resolve_credential_scope` in `backend/api/org_rollout.py`). One that names no
organization (made before organizations existed), or names the personal
organization but no team, acts in the personal organization's default team,
where personal rows live.

Every request re-checks the owner's membership there, so a credential stops
working the moment its owner stops being an active member:

- v1, v2 and the MCP server check that the owner is still an active member of
  the credential's organization, and of the team it is pinned to
  (`resolve_credential_scope_of` in `backend/api/external/v2/tenancy.py`); an
  organization deleted since refuses it too.
- On v2, a credential not pinned to a team may pick one of its organization's
  teams per request with `X-Team-Id`, and the owner's active membership of
  that team is checked the same way; a pinned credential refuses the header.
- Removing a member from an organization revokes the keys they made there
  (`finalize_org_member_removal`); their keys for other organizations stay.

## Release checks

- Preserve the database and artifact backups and verify the restore procedure.
- Test migrations against a representative isolated copy before enabling users.
- Before `20261104140000_one_personal_team_slot`, count read-only the rows in a
  personal organization with `teamId` NULL in each of its tables. It moves them
  in one transaction, and creating its triggers holds writes to all sixteen
  tables until it commits; past about a million executions, move
  `AgentGraphExecution` in a batched startup step instead.
- `20260827180000_assert_tenant_integrity` was edited after it shipped to
  branch databases. `prisma migrate deploy` doesn't compare checksums, but
  `prisma migrate dev` asks to reset; update that migration's checksum in
  `_prisma_migrations` instead.
- Deploy API, DatabaseManager, frontend, executor, scheduler, and other
  tenant-aware workers together; do not run old unscoped workers against
  tenant-scoped writes. Change no plan override
  (`OrganizationSubscription.entitlements`) until every server runs a version
  that reads it: one that asks an older DatabaseManager is told of none, and
  goes by the plan's tier.
- With organizations off, verify personal work and cleanup still function and
  shared controls, direct API requests, and shared-memory tools are unavailable.
- Turn organizations off with a shared context selected; ensure cached shared
  content disappears and personal default context is restored, including after
  reload.
- Test owner, member, and outsider authorization, membership revocation,
  credentials, private experts, and persisted executions with organizations on.
- Keep test and image evidence associated with its exact commit. Source tests do
  not establish deployment readiness, and older failures remain historical
  evidence.

Turning organizations off does not undo memberships or tenant-scoped data. Use
normal revocation to remove access. Rolling back application and data requires a
separately reviewed, coordinated restore; do not deploy an old unscoped version
over new tenant-scoped writes.
