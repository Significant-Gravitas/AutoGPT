import asyncio
import logging
from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from backend.data.stripe_subscription_facts import StripeSubscriptionFacts
    from backend.data.subscription_trial import TrialState
    from backend.notifications.checkout_backfill import OpenerPlan
    from backend.notifications.mailerlite_backfill import (
        Customer,
        PlannedChange,
        Subscription,
    )
    from backend.notifications.mailerlite_field_backfill import FieldPlan, Person

logger = logging.getLogger(__name__)

_ACCOUNT_PAGE = 5000
_SKIPPED_SINCE_PLAN = "opted out or seen in Iran or Russia since the plan (skipped)"


@click.command(name="mailerlite-backfill")
@click.option("--apply", is_flag=True, help="Write the changes. Without it, dry run.")
@click.option("--yes", is_flag=True, help="With --apply, skip the confirmation.")
@click.option(
    "--fields-only",
    is_flag=True,
    help="Only the status and date fields; leave group membership alone.",
)
@click.option(
    "--groups-only",
    is_flag=True,
    help="Only group membership; leave the status and date fields alone.",
)
def mailerlite_backfill_command(
    apply: bool, yes: bool, fields_only: bool, groups_only: bool
):
    """Put existing customers where the live MailerLite code would have.

    Groups: paying customers join the changelog unless they are in the
    onboarding tour; churned customers leave it. When
    MAILERLITE_TRIAL_GROUP_ID is set, the trial group ends up holding exactly
    the customers on a trial that is not set to cancel.

    Fields: every account with a Stripe customer that MailerLite already holds
    gets its subscription_status and dates, by the mapping PostHog's status
    comes from: only a paying subscriber is subscribed. Nobody is created
    here: a Stripe customer alone does not mean they opened checkout (the
    billing portal makes one too), so new people come only from
    mailerlite-checkout-backfill. Accounts without a Stripe customer are
    never read. Accounts that opted out of marketing, or that a signal places
    in Iran or Russia, are never written, removals included.

    Dry run by default: prints counts and one pseudonymised line per customer,
    and writes nothing. Idempotent, so a partial or repeated --apply is safe,
    and running it again resumes an interrupted one.
    """
    if fields_only and groups_only:
        raise click.UsageError("--fields-only and --groups-only exclude each other")
    # Keep Prisma and client chatter out of the report.
    logging.disable(logging.INFO)
    asyncio.run(
        _run(apply=apply, yes=yes, fields_only=fields_only, groups_only=groups_only)
    )


@click.command(name="mailerlite-checkout-backfill")
@click.option("--apply", is_flag=True, help="Write the changes. Without it, dry run.")
@click.option("--yes", is_flag=True, help="With --apply, skip the confirmation.")
def mailerlite_checkout_backfill_command(apply: bool, yes: bool):
    """Put everyone who opened Stripe checkout into the checkout openers group.

    An opener is an account with at least one Stripe Checkout Session; no
    other account is read or written. Each gets the fields GTM segments on:
    checkout_opened_date (their first session), email_type, signin_method,
    country and country_code (the Stripe billing address, else the browser's
    timezone), country_source and exclude_de_at, plus their status and dates.
    Openers who opted out of marketing, or whom a signal places in Iran or
    Russia, are counted and never written. Their onboarding role is
    onboarding-role-backfill's.

    Visits one person every two seconds, re-reading each just before the
    write so nothing the live checkout event wrote meanwhile is overwritten.
    Dry run by default,
    with counts only. Idempotent, so a repeated --apply resumes an interrupted
    one; run the dry run again afterwards to confirm nothing is left.
    """
    logging.disable(logging.INFO)
    asyncio.run(_run_checkout(apply=apply, yes=yes))


@click.command(name="mailerlite-fields")
@click.option("--apply", is_flag=True, help="Create the missing fields.")
def mailerlite_fields_command(apply: bool):
    """Create the MailerLite subscriber fields the backend writes, if missing.

    The notification service also creates them before its first field write,
    so this only sets them up ahead of time. Idempotent.
    """
    logging.disable(logging.INFO)
    asyncio.run(_fields(apply=apply))


async def _fields(*, apply: bool) -> None:
    from backend.notifications import mailerlite
    from backend.notifications.mailerlite import FIELD_TYPES, MailerLiteNotConfigured

    try:
        mailerlite._require_token()
        existing = await mailerlite.read_fields()
    except MailerLiteNotConfigured as e:
        raise click.ClickException(str(e))
    for field, kind in FIELD_TYPES.items():
        held = existing.get(field.value)
        if held is None:
            state = "missing"
        elif held != kind:
            state = f"exists as {held}, expected {kind}"
        else:
            state = "ok"
        click.echo(f"{field.value:<28} {kind:<5} {state}")
    if not apply:
        click.echo("\nDry run: nothing was created. Re-run with --apply to create.")
        return
    created = await mailerlite.ensure_fields()
    click.echo(f"\nCreated {len(created)} fields.")


async def _run(
    *, apply: bool, yes: bool, fields_only: bool, groups_only: bool = False
) -> None:
    from backend.data.db import connect, disconnect
    from backend.data.user import is_marketing_opted_out
    from backend.notifications import mailerlite, mailerlite_backfill
    from backend.notifications import mailerlite_field_backfill as field_backfill
    from backend.notifications.mailerlite import MailerLiteNotConfigured
    from backend.notifications.mailerlite_backfill import CHANGES
    from backend.util.settings import Settings

    if not Settings().secrets.stripe_api_key:
        raise click.ClickException("STRIPE_API_KEY is not set.")
    try:
        audience = None if fields_only else await mailerlite_backfill.read_audience()
        current = await field_backfill.read_current()
    except MailerLiteNotConfigured as e:
        raise click.ClickException(str(e))
    subscriptions = await _stripe_subscriptions()
    billing_countries = await stripe_billing_countries()
    await connect()
    try:
        people = await _people(subscriptions, billing_countries)
    finally:
        await disconnect()

    changes: "list[PlannedChange]" = []
    if audience is not None:
        customers = [_customer(p) for p in people if p.subscriptions]
        changes = mailerlite_backfill.plan(customers, audience)
        _report(changes, len(subscriptions) - len(customers))
    fields = field_backfill.plan([] if groups_only else people, current, create=False)
    if not groups_only:
        _report_fields(fields, len(people))

    if not apply:
        click.echo("\nDry run: nothing was written. Re-run with --apply to write.")
        return
    due = sum(d in CHANGES for c in changes for d in c.decisions)
    if not due and not fields.changes:
        click.echo("\nNothing to write.")
        return
    if not yes:
        click.confirm(
            f"\nWrite {due} group changes and {len(fields.changes)} field updates?",
            abort=True,
        )
    # Connected again for the writes: each is checked against the account as
    # it is now, since the plan is older (`consent.KeptOut`).
    await connect()
    try:
        if due and audience is not None:
            result = await mailerlite_backfill.apply(
                changes, audience, kept_out=is_marketing_opted_out
            )
            for decision in CHANGES:
                click.echo(
                    f"{decision.value}: {result.succeeded[decision]} ok, "
                    f"{result.failed[decision]} failed"
                )
            click.echo(f"{_SKIPPED_SINCE_PLAN}: {result.skipped}")
        if fields.changes:
            await mailerlite.ensure_fields()
            ok, failed, skipped = await field_backfill.apply(
                fields.changes, _progress, kept_out=is_marketing_opted_out
            )
            click.echo(
                f"fields: {ok} ok, {failed} failed, {skipped} {_SKIPPED_SINCE_PLAN}"
            )
    finally:
        await disconnect()


async def _stripe_subscriptions() -> "dict[str, list[StripeSubscriptionFacts]]":
    """Every Stripe subscription, by customer ID, listed as the lifecycle
    sweep lists them, so the status follows the same rules."""
    import stripe

    from backend.data.posthog_lifecycle_sync import all_subscriptions_by_customer
    from backend.util.settings import Settings

    stripe.api_key = Settings().secrets.stripe_api_key
    return await all_subscriptions_by_customer()


async def stripe_billing_countries(
    sessions: list[dict] | None = None,
) -> dict[str, str]:
    """Every Stripe customer's billing country, by customer ID: the
    Customer's address, else one a Checkout Session collected. Checkouts
    from before they set `customer_update` never copied the address onto
    the Customer. An Iranian or Russian country from any of them wins, so
    the exclusion sees it (`consent.py`). Pass `sessions` when they are
    already listed."""
    import stripe

    from backend.data.stripe_client import stripe_call, stripe_dict, stripe_list_items
    from backend.notifications.audience_enrichment import billing_country
    from backend.util.settings import Settings

    stripe.api_key = Settings().secrets.stripe_api_key
    countries: dict[str, str] = {}
    page = await stripe_call(stripe.Customer.list_async, limit=100)
    async for customer in stripe_list_items(page):
        country = stripe_dict(customer.address).get("country")
        _keep_country(countries, customer.id, country)
    for session in sessions if sessions is not None else await checkout_sessions():
        customer = session.get("customer")
        if isinstance(customer, str):
            _keep_country(countries, customer, billing_country(session))
    return countries


async def checkout_sessions() -> list[dict]:
    """Every Stripe Checkout Session."""
    import stripe

    from backend.data.stripe_client import stripe_call, stripe_dict, stripe_list_items

    page = await stripe_call(stripe.checkout.Session.list_async, limit=100)
    return [stripe_dict(session) async for session in stripe_list_items(page)]


def first_opens(sessions: list[dict]) -> dict[str, int]:
    """When each Stripe customer first opened checkout: its first Checkout
    Session's creation, as a Unix timestamp, by customer ID."""
    opens: dict[str, int] = {}
    for session in sessions:
        customer = session.get("customer")
        if isinstance(customer, str):
            created = int(session["created"])
            opens[customer] = min(opens.get(customer, created), created)
    return opens


def _keep_country(
    countries: dict[str, str], customer_id: str, country: str | None
) -> None:
    """Hold `country` for the customer unless it already has one, or the one
    it has is not excluded and this one is."""
    from backend.notifications.audience_enrichment import excluded_country

    if not country:
        return
    held = countries.get(customer_id)
    if held is None or (excluded_country((country,)) and not excluded_country((held,))):
        countries[customer_id] = str(country)


def _subscription(
    sub: "StripeSubscriptionFacts", trial: "TrialState | None"
) -> "Subscription":
    """The fields the group backfill reads (`mailerlite_backfill.classify`)."""
    from backend.notifications.mailerlite_backfill import Subscription

    return Subscription(
        id=sub.id,
        status=sub.status,
        cancel_at_period_end=sub.cancel_at_period_end,
        from_trial=sub.trial_enrollment_id is not None,
        converted=trial is not None
        and trial.converted_at is not None
        and trial.subscription_id == sub.id,
    )


async def _refresh(person: "Person") -> "Person":
    """The person with their subscriptions as Stripe has them now and their
    trial row as it is now, so the checkout backfill writes the current
    status rather than its snapshot's: a trial that converts during the run
    is not written back as a trial. An unreadable trial row raises, and the
    person is left for the next run."""
    import prisma.models

    from backend.data.posthog_lifecycle_sync import list_customer_subscriptions
    from backend.data.subscription_trial import TrialState

    subscriptions = (
        await list_customer_subscriptions(person.stripe_customer_id)
        if person.stripe_customer_id
        else []
    )
    row = await prisma.models.SubscriptionTrial.prisma().find_unique(
        where={"userId": person.user_id}
    )
    return person.model_copy(
        update={
            "subscriptions": subscriptions,
            "trial": TrialState.from_db(row) if row else None,
        }
    )


async def _people(
    subscriptions: "dict[str, list[StripeSubscriptionFacts]]",
    billing_countries: dict[str, str],
) -> "list[Person]":
    """Every account with a Stripe customer, paged, with its Stripe
    subscriptions, trial and billing country. Accounts without one never
    reached checkout, so they are not read at all. Having one is not proof of
    a checkout either: callers that create MailerLite subscribers must also
    check for a Checkout Session. The account's email is used, as the live
    handlers do, never Stripe's. An account whose trial row can't be read is
    left out, rather than written as if it had no trial."""
    import prisma.models

    from backend.notifications.mailerlite_field_backfill import Person

    trials = await _trials()
    people: list[Person] = []
    cursor: str | None = None
    while True:
        page = await prisma.models.User.prisma().find_many(
            where={"NOT": [{"stripeCustomerId": None}]},
            take=_ACCOUNT_PAGE,
            order={"id": "asc"},
            **({"cursor": {"id": cursor}, "skip": 1} if cursor else {}),
        )
        for user in page:
            if user.id in trials and trials[user.id] is None:
                continue
            people.append(
                Person(
                    user_id=user.id,
                    email=user.email,
                    created_at=user.createdAt,
                    subscriptions=subscriptions.get(user.stripeCustomerId or "", []),
                    trial=trials.get(user.id),
                    stripe_customer_id=user.stripeCustomerId,
                    timezone=user.timezone,
                    marketing_opt_out_at=user.marketingOptOutAt,
                    billing_country=billing_countries.get(user.stripeCustomerId or ""),
                    excluded_country=user.marketingExcludedCountry,
                )
            )
        if len(page) < _ACCOUNT_PAGE:
            return people
        cursor = page[-1].id


async def _trials() -> "dict[str, TrialState | None]":
    """Every trial row by user ID. None marks one that can't be read."""
    import prisma.models

    from backend.data.subscription_trial import TrialState

    trials: dict[str, TrialState | None] = {}
    for row in await prisma.models.SubscriptionTrial.prisma().find_many():
        try:
            trials[row.userId] = TrialState.from_db(row)
        except Exception:
            trials[row.userId] = None
            logger.warning(
                f"Unreadable trial row for user {row.userId}; account skipped",
                exc_info=True,
            )
    return trials


def _customer(person: "Person") -> "Customer":
    from backend.notifications.mailerlite_backfill import Customer

    return Customer(
        user_id=person.user_id,
        email=person.email,
        subscriptions=[_subscription(s, person.trial) for s in person.subscriptions],
        marketing_opt_out_at=person.marketing_opt_out_at,
        timezone=person.timezone,
        billing_country=person.billing_country,
        excluded_country=person.excluded_country,
    )


def _report(changes: "list[PlannedChange]", unmatched: int) -> None:
    from collections import Counter

    from backend.notifications.mailerlite import pseudonym

    for change in changes:
        click.echo(
            f"{pseudonym(change.customer.email)}  {change.standing.value:<16}  "
            + ", ".join(d.value for d in change.decisions)
        )
    counts = Counter(d.value for c in changes for d in c.decisions)
    click.echo(f"\n{len(changes)} customers with an account")
    click.echo(f"{unmatched} Stripe customers with no account (skipped)")
    for name, count in sorted(counts.items()):
        click.echo(f"  {name}: {count}")


def _report_fields(plan: "FieldPlan", accounts: int) -> None:
    from backend.notifications.mailerlite_backfill import (
        BATCH_SIZE,
        UPSERT_BATCH_INTERVAL_SECONDS,
    )

    click.echo(f"\nFields for {accounts} accounts")
    for status, count in plan.statuses.items():
        click.echo(f"  {status.value}: {count}")
    click.echo(f"  invalid email (skipped): {plan.invalid}")
    click.echo(f"  opted out of marketing (skipped): {plan.opted_out}")
    click.echo(f"  placed in Iran or Russia (skipped): {plan.excluded_country}")
    click.echo(f"  not in MailerLite (skipped): {plan.not_held}")
    click.echo(
        f"{len(plan.changes)} existing MailerLite subscribers to update "
        "(nobody is created here; see mailerlite-checkout-backfill)"
    )
    batches = -(-len(plan.changes) // BATCH_SIZE)
    minutes = batches * UPSERT_BATCH_INTERVAL_SECONDS / 60
    click.echo(f"About {batches} batches, {minutes:.0f} minutes at the import limit")


def _progress(done: int, total: int) -> None:
    click.echo(f"fields: {done}/{total} written")


async def _run_checkout(*, apply: bool, yes: bool) -> None:
    import stripe

    from backend.data.db import connect, disconnect
    from backend.data.user import is_marketing_opted_out
    from backend.notifications import checkout_backfill, mailerlite
    from backend.notifications import mailerlite_field_backfill as field_backfill
    from backend.notifications.mailerlite import MailerLiteNotConfigured
    from backend.notifications.mailerlite_backfill import _read_group
    from backend.util.settings import Settings

    settings = Settings()
    if not settings.secrets.stripe_api_key:
        raise click.ClickException("STRIPE_API_KEY is not set.")
    group_id = settings.config.mailerlite_checkout_group_id
    if not group_id:
        raise click.ClickException("MAILERLITE_CHECKOUT_GROUP_ID is not set.")
    try:
        mailerlite._require_token()
        current = await field_backfill.read_current()
        members = await _read_group(group_id)
    except MailerLiteNotConfigured as e:
        raise click.ClickException(str(e))

    stripe.api_key = settings.secrets.stripe_api_key
    # Listed once, for the first opens and the billing countries alike.
    sessions = await checkout_sessions()
    first_open = first_opens(sessions)
    billing_countries = await stripe_billing_countries(sessions)
    subscriptions = await _stripe_subscriptions()

    await connect()
    try:
        people = await _people(subscriptions, billing_countries)
        providers = await signin_providers_by_account()
    finally:
        await disconnect()

    openers = [
        checkout_backfill.Opener(
            person=person,
            opened_at=first_open[person.stripe_customer_id],
            signin_providers=providers.get(person.user_id, []),
            stripe_country=person.billing_country,
        )
        for person in people
        if person.stripe_customer_id in first_open
    ]
    linked = {p.stripe_customer_id for p in people}
    plan = checkout_backfill.plan(openers, current, members)
    _report_checkout(
        plan,
        sessions_unlinked=len(set(first_open) - linked),
        customers_without_session=len(people) - len(openers),
    )

    if not apply:
        click.echo("\nDry run: nothing was written. Re-run with --apply to write.")
        return
    if not plan.changes:
        click.echo("\nNothing to write.")
        return
    if not yes:
        click.confirm(
            f"\nWrite {len(plan.changes)} checkout openers to MailerLite?", abort=True
        )
    await mailerlite.ensure_fields()
    # Connected again for the writes: each opener is checked against the
    # account as it is now, since the plan is older (`consent.KeptOut`).
    await connect()
    try:
        ok, failed, skipped = await checkout_backfill.apply(
            plan.changes,
            group_id,
            _checkout_progress,
            refresh=_refresh,
            kept_out=is_marketing_opted_out,
        )
    finally:
        await disconnect()
    _finish_checkout(ok, failed, skipped)


def _finish_checkout(ok: int, failed: int, skipped: int) -> None:
    """Report the run, and fail it when anyone was not written: the run goes
    on past each failure, but a Job or script must not read a partial run as
    done. A rerun retries only what is left."""
    click.echo(
        f"checkout openers: {ok} ok, {failed} failed, {skipped} already up to "
        "date or no longer to be written"
    )
    if failed:
        raise click.ClickException(
            f"{failed} checkout openers were not written (the log says why); "
            "run again to retry them"
        )
    click.echo("Run the dry run again to confirm nothing is left.")


async def signin_providers_by_account() -> dict[str, list[str]]:
    """Every account's Better Auth providers, by account id."""
    from backend.data.db import query_raw_with_schema

    rows = await query_raw_with_schema(
        'SELECT "userId" AS user_id, "providerId" AS provider '
        'FROM {schema_prefix}"UserAuthAccount"'
    )
    providers: dict[str, list[str]] = {}
    for row in rows:
        providers.setdefault(str(row["user_id"]), []).append(str(row["provider"]))
    return providers


def _report_checkout(
    plan: "OpenerPlan", *, sessions_unlinked: int, customers_without_session: int
) -> None:
    from backend.notifications.checkout_backfill import WRITE_INTERVAL_SECONDS

    def counts(values: dict[str, int], limit: int = 15) -> str:
        top = sorted(values.items(), key=lambda kv: -kv[1])[:limit]
        return ", ".join(f"{k}={v}" for k, v in top)

    click.echo(
        f"Checkout openers (accounts with a Stripe Checkout Session): {plan.openers}"
    )
    click.echo(
        f"  Stripe customers with a session but no account (skipped): {sessions_unlinked}"
    )
    click.echo(
        f"  Accounts with a Stripe customer but no session (skipped): {customers_without_session}"
    )
    click.echo("  Accounts without a Stripe customer: never read or written")
    click.echo(f"  invalid email (skipped): {plan.invalid}")
    click.echo(f"  opted out of marketing (skipped): {plan.opted_out}")
    click.echo(f"  placed in Iran or Russia (skipped): {plan.excluded_country}")
    click.echo(f"\nCountry source: {counts(plan.country_sources)}")
    click.echo(f"Countries: {counts(plan.countries)}")
    click.echo(f"exclude_de_at=yes: {plan.exclude_de_at}")
    click.echo(f"Email types: {counts(plan.email_types)}")
    click.echo(f"Sign-in methods: {counts(plan.signin_methods)}")
    new = sum(c.new for c in plan.changes)
    joins = sum(c.joins for c in plan.changes)
    click.echo(
        f"\n{len(plan.changes)} to write: {new} new MailerLite subscribers, "
        f"{len(plan.changes) - new} existing ones updated, {joins} joining the group"
    )
    minutes = len(plan.changes) * WRITE_INTERVAL_SECONDS / 60
    click.echo(f"About {minutes:.0f} minutes at one person every two seconds")


def _checkout_progress(done: int, total: int) -> None:
    click.echo(f"checkout openers: {done}/{total} written")
