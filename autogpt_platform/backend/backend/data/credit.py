import asyncio
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, get_args
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import stripe
from prisma.enums import (
    CreditRefundRequestStatus,
    CreditTransactionType,
    NotificationType,
    SubscriptionTier,
)
from prisma.errors import DataError, PrismaError, UniqueViolationError
from prisma.models import (
    CreditRefundRequest,
    CreditTransaction,
    User,
    UserBalance,
)
from prisma.types import (
    CreditRefundRequestCreateInput,
    CreditTransactionWhereInput,
    UserUpdateInput,
)
from pydantic import BaseModel

from backend.api.features.admin.model import UserHistoryResponse
from backend.api.features.billing.credits.auto_top_up_lock import auto_top_up_setup_lock
from backend.data import subscription_activation, subscription_trial_stripe
from backend.data.account_deletion import refuse_closed_account
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.checked_calls import after_the_check
from backend.data.credit_admin_lookup import search_history_keys, user_emails
from backend.data.credit_history import get_credit_history
from backend.data.db import query_raw_with_schema, transaction
from backend.data.db_errors import (
    UNIQUE_VIOLATION,
    database_out_of_reach,
    sqlstate,
)
from backend.data.includes import MAX_CREDIT_REFUND_REQUESTS_FETCH
from backend.data.model import (
    AutoTopUpConfig,
    RefundRequest,
    TopUpType,
    TransactionHistory,
)
from backend.data.model import User as AppUser
from backend.data.model import UserCreditTransactionAdminView
from backend.data.notifications import (
    NotificationEventModel,
    NotificationResult,
    OpsData,
)
from backend.data.posthog_lifecycle_sync import schedule_posthog_lifecycle_sync
from backend.data.refund_notice import notice_sent, remember_notice
from backend.data.spend_view import SpendView
from backend.data.stripe_authentication import requires_authentication
from backend.data.stripe_billing_period import billing_period
from backend.data.stripe_client import (
    REFUSED_UNDONE,
    StripeNotAsked,
    api_base_override,
    stripe_call,
    stripe_dict,
    stripe_list_items,
)
from backend.data.stripe_invoice_payments import paid_outside_stripe
from backend.data.subscription_checkout import (
    CLASSIC_BILLING_MODE,
    ensure_no_unconverted_trial,
    expire_all_open_checkouts,
    expire_if_account_closed,
    expire_other_subscription_checkouts,
    subscription_checkout_lock,
)
from backend.data.subscription_lookup_cache import (
    ActiveSubscription,
    invalidate_active_subscription_cache,
    read_active_subscription,
)
from backend.data.subscription_pending_cache import (
    PENDING_CHANGES,
    PendingChange,
    invalidate_pending_subscription_change,
)
from backend.data.subscription_trial import get_subscription_trial
from backend.data.subscription_upgrade_cache import discard_subscription_upgrade_preview
from backend.data.subscription_upgrade_models import (
    StoredUpgradePreview,
    UpgradePreviewUnavailable,
)
from backend.data.top_up_candidates import WINDOW_DAYS
from backend.data.top_up_ledger import (
    close_unactivated_top_up,
    closed_without_credits,
    mark_not_charged,
)
from backend.data.top_up_payment import (
    ATTEMPT_ID_METADATA,
    NOT_CHARGED_METADATA,
    DisputeRule,
    accept_open_dispute,
    alert_activation_not_confirmed,
    current_dispute,
    dispute_rule,
    top_up_payment_metadata,
    unactivated_top_up,
)
from backend.data.user import get_user_by_id, get_user_email_by_id
from backend.data.wallet_payment_state import invoice_paid_from_wallet
from backend.notifications.queue import queue_notification_async
from backend.util import posthog_client
from backend.util.cache import cached
from backend.util.exceptions import (
    InsufficientBalanceError,
    NotAuthorizedError,
    NotFoundError,
    TopUpActivationUnconfirmedError,
)
from backend.util.feature_flag import Flag, get_feature_flag_value
from backend.util.json import SafeJson, dumps
from backend.util.metrics import DiscordChannel, discord_send_alert
from backend.util.models import Pagination
from backend.util.posthog_events import PostHogEvent
from backend.util.retry import create_retry_decorator
from backend.util.settings import Settings

if TYPE_CHECKING:
    from backend.blocks._base import Block, BlockCost
    from backend.data.onboarding import OnboardingStep

settings = Settings()
stripe.api_key = settings.secrets.stripe_api_key
if api_base := api_base_override(
    settings.config.stripe_api_base, settings.secrets.stripe_api_key
):
    stripe.api_base = api_base
logger = logging.getLogger(__name__)
# Enabling a credit transaction is safe to repeat: it enables only an inactive
# transaction, so one an earlier try enabled is left as it is. A top-up enables
# its transaction after its payment is taken, so it is tried again while the
# database is out of reach (`database_out_of_reach`): its connection lost, or
# no pooled connection free, whether answered busy or, after its call's
# earlier writes, as Prisma's own error. Anything else it raises is its answer.
# It takes at most `ENABLE_TRANSACTION_ATTEMPTS` tries, each waiting at most
# its process's pool wait for a connection, with at most
# `ENABLE_TRANSACTION_MAX_WAIT_SECONDS` between them: in the database manager,
# whose pool wait is 10 s, 66 s besides the queries' own time, well inside its
# clients' 300 s call timeout, so none of them sends the call again on top
# (`credit_enable_retry_test` keeps it inside).
# Out of tries, it raises `TopUpActivationUnconfirmedError`, which no client
# sends again: a try whose connection was lost may have made the transaction
# active all the same, so whether it is active is left to whoever settles it.
ENABLE_TRANSACTION_ATTEMPTS = 5
ENABLE_TRANSACTION_MAX_WAIT_SECONDS = 4.0
_tried_while_the_database_is_out_of_reach = create_retry_decorator(
    max_attempts=ENABLE_TRANSACTION_ATTEMPTS,
    max_wait=ENABLE_TRANSACTION_MAX_WAIT_SECONDS,
    context="Enabling a credit transaction",
    retry_if=database_out_of_reach,
)
base_url = settings.config.frontend_base_url or settings.config.platform_base_url

# Constants for test compatibility
POSTGRES_INT_MAX = 2147483647
POSTGRES_INT_MIN = -2147483648

BillingCycle = Literal["monthly", "yearly"]


class UsageTransactionMetadata(BaseModel):
    graph_exec_id: str | None = None
    graph_id: str | None = None
    # Set instead of the graph fields when the usage came from an AutoPilot chat.
    chat_session_id: str | None = None
    node_id: str | None = None
    node_exec_id: str | None = None
    block_id: str | None = None
    block: str | None = None
    input: dict[str, Any] | None = None
    reason: str | None = None


class InvoiceListItem(BaseModel):
    """A single invoice surfaced from Stripe for the billing UI.

    Mirrors the subset of `stripe.Invoice` we expose to the client. ``hosted_invoice_url``
    opens the Stripe-hosted view; ``invoice_pdf_url`` lets users download the PDF directly.

    ``total_cents`` is the invoice total (what the user owes / will be charged); use it
    for the displayed amount. ``amount_paid_cents`` is what Stripe has actually settled
    so far — `0` for ``open``/``draft`` invoices — and is kept for callers that need to
    show outstanding balances separately.
    """

    id: str
    number: str | None = None
    created_at: datetime
    total_cents: int
    amount_paid_cents: int
    currency: str = "usd"
    status: str
    description: str | None = None
    hosted_invoice_url: str | None = None
    invoice_pdf_url: str | None = None


# Stripe rejects metadata values longer than 500 chars with an
# invalid_request_error. DataFast IDs are short, but the values arrive from a
# client-controlled header, so we validate them to keep attribution strictly
# best-effort: a malformed ID must never break Checkout.
_STRIPE_METADATA_VALUE_MAX_LEN = 500

# Stripe fills this in the URL it redirects to, never in the success_url we keep.
CHECKOUT_SESSION_ID_PLACEHOLDER = "{CHECKOUT_SESSION_ID}"

# Stripe caps a USD charge at 8 digits, $999,999.99 (https://stripe.com/docs/currencies).
MAX_TOP_UP_AMOUNT = 99_999_900


class LedgerRow(Protocol):
    """What either credit ledger's row says of a charge: the user's
    (`CreditTransaction`) or an organization's (`OrgCreditTransaction`)."""

    @property
    def type(self) -> CreditTransactionType: ...

    @property
    def amount(self) -> int: ...

    @property
    def isActive(self) -> bool: ...


def repeats_the_charge(spent: LedgerRow, cost: int) -> bool:
    """Whether *spent*, the ledger's row under a spend's key, is the charge a
    resend of that spend repeats: a usage row for the same amount, still
    active. The org ledger also asks for the same member and team
    (`backend.data.org_credit`)."""
    return (
        spent.type == CreditTransactionType.USAGE
        and spent.amount == -cost
        and spent.isActive
    )


def _sanitize_datafast_id(value: str | None) -> str | None:
    """Validate a client-supplied DataFast ID for use as Stripe metadata.

    Returns the trimmed value, or None when it is blank, contains control
    characters, or exceeds Stripe's metadata limit. An invalid ID is dropped
    rather than truncated — a partial ID is useless for attribution and would
    only pollute the Checkout metadata.
    """
    if not value:
        return None
    normalized = value.strip()
    if not normalized or len(normalized) > _STRIPE_METADATA_VALUE_MAX_LEN:
        return None
    if any(ord(ch) < 0x20 for ch in normalized):
        return None
    return normalized


def _datafast_metadata(
    visitor_id: str | None, session_id: str | None
) -> dict[str, str]:
    """Build Stripe metadata for DataFast revenue attribution.

    Only includes IDs that are actually present (and valid) so we never send the
    literal string "None" or a value Stripe would reject. Returns an empty dict
    when neither is set, which Stripe accepts as "no metadata".
    """
    metadata: dict[str, str] = {}
    if visitor := _sanitize_datafast_id(visitor_id):
        metadata["datafast_visitor_id"] = visitor
    if session := _sanitize_datafast_id(session_id):
        metadata["datafast_session_id"] = session
    return metadata


class UserCreditBase(ABC):
    @abstractmethod
    async def get_credits(
        self, user_id: str, organization_id: str | None = None
    ) -> int:
        """
        Get the current credits for the user.

        Returns:
            int: The current credits for the user.
        """
        pass

    @abstractmethod
    async def get_transaction_history(
        self,
        user_id: str,
        transaction_count_limit: int,
        transaction_time_ceiling: datetime | None = None,
        transaction_type: str | None = None,
        cursor: str | None = None,
        viewer_organization_id: str | None = None,
        spend_view: SpendView | None = None,
    ) -> TransactionHistory:
        """
        Get the credit transactions for the user.

        Args:
            user_id (str): The user ID.
            transaction_count_limit (int): The transaction count limit.
            transaction_time_ceiling (datetime): The upper bound of the transaction time.
            transaction_type (str): The transaction type filter.
            spend_view (SpendView): Which of an organization's charges the
                reader sees; an organization's wallet needs it.

        Returns:
            TransactionHistory: The credit transactions for the user.
        """
        pass

    @abstractmethod
    async def get_refund_requests(self, user_id: str) -> list[RefundRequest]:
        """
        Get the refund requests for the user.

        Args:
            user_id (str): The user ID.

        Returns:
            list[RefundRequest]: The refund requests for the user.
        """
        pass

    @abstractmethod
    async def spend_credits(
        self,
        user_id: str,
        cost: int,
        metadata: UsageTransactionMetadata,
        fail_insufficient_credits: bool = True,
        transaction_key: str | None = None,
    ) -> int:
        """
        Spend the credits for the user based on the cost.

        Args:
            user_id (str): The user ID.
            cost (int): The cost to spend.
            metadata (UsageTransactionMetadata): The metadata of the transaction.
            fail_insufficient_credits (bool): When True (default) raise
                InsufficientBalanceError if the wallet can't cover the spend.
                When False the spend is recorded unconditionally and the
                balance may go negative — used by post-flight reconciliation
                so a delta charge that exceeds the wallet is captured as
                debt instead of silently leaking.
            transaction_key (str | None): A key the caller mints once per
                charge, and sends again with it when the charge is sent
                again, as the database manager's client does when an answer
                is lost. A spend whose key is already in the ledger was made:
                it debits nothing again and returns the balance it left. None
                makes each call a spend of its own.

        Returns:
            int: The remaining balance.
        """
        pass

    @abstractmethod
    async def top_up_credits(
        self,
        user_id: str,
        amount: int,
        organization_id: str | None = None,
        idempotency_key: str | None = None,
    ):
        """
        Top up the credits for the user.

        Args:
            user_id (str): The user ID.
            amount (int): The amount to top up.
            idempotency_key (str | None): Identifies the request. A top-up
                already credited under this key returns without charging again.
        """
        pass

    async def finish_paid_top_ups(self, user_id: str) -> None:
        """Credit what the wallet's card has already paid for and the balance
        doesn't show yet. A wallet without a card has nothing to finish."""

    async def topped_up_since(self, user_id: str, moment: datetime) -> bool:
        """Whether a top-up was credited to the wallet since *moment*, by the
        database's clock (`database_time`)."""
        return False

    async def awaits_confirmation(self, user_id: str) -> bool:
        """Whether an earlier request's charge may still go through: it was sent
        moments ago and nobody knows yet how it ended."""
        return False

    @abstractmethod
    async def grant_credits(
        self,
        user_id: str,
        amount: int,
        reason: str,
        transaction_key: str | None = None,
    ) -> int:
        """
        Grant non-purchased credits to the user (no Stripe charge).

        Use this for any credit movement that is NOT a user-initiated Stripe
        checkout: in-app refunds for failed services, beta-tester top-ups,
        manual corrections, subscription credit grants, etc. Writes a
        ``GRANT`` row so the dashboard does not misreport free credits as
        ``TOP_UP`` (which is reserved for real Stripe checkouts).

        Args:
            user_id (str): The user ID.
            amount (int): The amount of credits to grant (positive).
            reason (str): Human-readable reason recorded in transaction metadata.
            transaction_key (str | None): Optional deterministic key for
                idempotent retries.  If supplied and a row already exists with
                this key for the user, the existing balance is returned
                without inserting a new row.

        Returns:
            int: The new balance after the grant.
        """
        pass

    @abstractmethod
    async def onboarding_reward(
        self, user_id: str, credits: int, step: "OnboardingStep"
    ) -> bool:
        """
        Reward the user with credits for completing an onboarding step.
        Won't reward if the user has already received credits for the step.

        Args:
            user_id (str): The user ID.
            credits (int): The amount to reward.
            step (OnboardingStep): The onboarding step identifier. Imported under
                ``TYPE_CHECKING`` only, to avoid a circular import with
                ``backend.data.onboarding``.

        Returns:
            bool: True if rewarded, False if already rewarded.
        """
        pass

    @abstractmethod
    async def top_up_intent(
        self,
        user_id: str,
        amount: int,
        datafast_visitor_id: str | None = None,
        datafast_session_id: str | None = None,
    ) -> str:
        """
        Create a payment intent to top up the credits for the user.

        Args:
            user_id (str): The user ID.
            amount (int): The amount of credits to top up.
            datafast_visitor_id (str | None): DataFast visitor ID for attribution.
            datafast_session_id (str | None): DataFast session ID for attribution.

        Returns:
            str: The redirect url to the payment page.
        """
        pass

    @abstractmethod
    async def top_up_refund(
        self, user_id: str, transaction_key: str, metadata: dict[str, str]
    ) -> int:
        """
        Refund the top-up transaction for the user.

        Args:
            user_id (str): The user ID.
            transaction_key (str): The top-up transaction key to refund.
            metadata (dict[str, str]): The metadata of the refund.

        Returns:
            int: The amount refunded.
        """
        pass

    @abstractmethod
    async def deduct_credits(
        self,
        request: stripe.Refund | stripe.Dispute,
    ):
        """
        Deduct the credits for the user based on the dispute or refund of the top-up.

        Args:
            request (stripe.Refund | stripe.Dispute): The refund or dispute request.
        """
        pass

    @abstractmethod
    async def handle_dispute(self, dispute: stripe.Dispute):
        """
        Handle the dispute for the user based on the dispute request.

        Args:
            dispute (stripe.Dispute): The dispute request.
        """
        pass

    @abstractmethod
    async def fulfill_checkout(
        self, *, session_id: str | None = None, user_id: str | None = None
    ):
        """
        Fulfill the Stripe checkout session.

        Args:
            session_id (str | None): The checkout session ID. Will try to fulfill most recent if None.
            user_id (str | None): The user ID must be provided if session_id is None.
        """
        pass

    async def create_billing_portal_session(self, user_id: str) -> str | None:
        """Return a Stripe billing-portal URL, or None when there is nothing
        to manage.

        The billing page requests this on load, so it must NOT create a Stripe
        Customer as a side effect (same contract as ``list_invoices``). A user
        with no customer has no card, invoices, or subscription to manage, and
        creating one here would make an admin-granted plan look Stripe-billed
        to the reconciliation sweep, which would then revoke it to NO_TIER.
        Checkout still provisions the customer when the user actually buys.
        """
        user = await get_user_by_id(user_id)
        if not user.stripe_customer_id:
            return None
        session = await stripe_call(
            stripe.billing_portal.Session.create_async,
            customer=user.stripe_customer_id,
            return_url=base_url + "/settings/billing",
        )
        return session.url

    async def list_invoices(
        self, user_id: str, limit: int = 24
    ) -> list["InvoiceListItem"]:
        """List recent Stripe invoices for the given user.

        Defaults to the most-recent ``limit`` invoices. Concrete subclasses
        override this with the actual Stripe call; ``DisabledUserCredit``
        returns an empty list so the UI degrades gracefully when credits
        are disabled.
        """
        return []

    async def activate_paid_top_up(
        self, user_id: str, transaction_key: str, payment_intent: stripe.PaymentIntent
    ) -> int | None:
        """Activate the inactive top-up *payment_intent* paid for, as the
        top-up itself does once its charge succeeds: its credits added, keyed
        by the payment, the payment stored. Only the row of the attempt the
        payment names is activated, so a later top-up that reused
        *transaction_key* is never touched. The balance; None when nothing of
        that attempt was left inactive under *transaction_key*."""
        attempt_id = stripe_dict(payment_intent.metadata).get(ATTEMPT_ID_METADATA)
        if not attempt_id:
            return None
        return await self._enable_transaction(
            transaction_key=transaction_key,
            user_id=user_id,
            metadata=SafeJson({"payment_intent": payment_intent}),
            new_transaction_key=str(payment_intent.id),
            attempt_id=attempt_id,
        )

    @staticmethod
    def time_now() -> datetime:
        return datetime.now(timezone.utc)

    # ====== Transaction Helper Methods ====== #
    # Any modifications to the transaction table should only be done through these methods #

    async def _get_credits(self, user_id: str) -> tuple[int, datetime]:
        """
        Returns the current balance of the user & the latest balance snapshot time.
        """
        # Check UserBalance first for efficiency and consistency
        user_balance = await UserBalance.prisma().find_unique(where={"userId": user_id})
        if user_balance:
            return user_balance.balance, user_balance.updatedAt

        # Fallback to transaction history computation if UserBalance doesn't exist
        top_time = self.time_now()
        snapshot = await CreditTransaction.prisma().find_first(
            where={
                "userId": user_id,
                "createdAt": {"lte": top_time},
                "isActive": True,
                "NOT": [{"runningBalance": None}],
            },
            order={"createdAt": "desc"},
        )
        datetime_min = datetime.min.replace(tzinfo=timezone.utc)
        snapshot_balance = snapshot.runningBalance or 0 if snapshot else 0
        snapshot_time = snapshot.createdAt if snapshot else datetime_min

        return snapshot_balance, snapshot_time

    async def _enable_transaction(
        self,
        transaction_key: str,
        user_id: str,
        metadata: SafeJson,
        new_transaction_key: str | None = None,
        attempt_id: str | None = None,
    ):
        """Make an inactive transaction active, its amount added to the
        balance; None when it is missing or already active, or, given
        *attempt_id*, when the row under the key was written by another
        top-up attempt. Tried again while the database is out of reach
        (`_tried_while_the_database_is_out_of_reach`), then
        `TopUpActivationUnconfirmedError`, naming the payment and the
        transaction."""
        try:
            return await self._enable_inactive_transaction(
                transaction_key,
                user_id,
                metadata,
                new_transaction_key,
                attempt_id=attempt_id,
            )
        except Exception as error:
            if not database_out_of_reach(error):
                raise
            payment = (
                f"Payment {new_transaction_key}"
                if new_transaction_key
                else "The payment"
            )
            raise TopUpActivationUnconfirmedError(
                f"{payment} went through, but the activation of credit "
                f"transaction {transaction_key} of user {user_id} could not be "
                f"confirmed: the database stayed out of reach for "
                f"{ENABLE_TRANSACTION_ATTEMPTS} tries ({error})"
            ) from error

    @_tried_while_the_database_is_out_of_reach
    async def _enable_inactive_transaction(
        self,
        transaction_key: str,
        user_id: str,
        metadata: SafeJson,
        new_transaction_key: str | None,
        attempt_id: str | None = None,
    ):
        # First check if transaction exists and is inactive (safety check)
        transaction = await CreditTransaction.prisma().find_first(
            where={
                "transactionKey": transaction_key,
                "userId": user_id,
                "isActive": False,
            }
        )
        if not transaction:
            # Transaction doesn't exist or is already active, return early
            return None

        # Atomic operation to enable transaction and update user balance using
        # UserBalance. Both rows are locked: the balance so the add is serial,
        # and the transaction so a second fulfilment of the same payment, which
        # passed the check above before the first committed, adds nothing.
        result = await query_raw_with_schema(
            """
            WITH user_balance_lock AS (
                SELECT 
                    $2::text as userId, 
                    COALESCE(
                        (SELECT balance FROM {schema_prefix}"UserBalance" WHERE "userId" = $2 FOR UPDATE),
                        -- Fallback: compute balance from transaction history if UserBalance doesn't exist
                        (SELECT COALESCE(ct."runningBalance", 0) 
                         FROM {schema_prefix}"CreditTransaction" ct 
                         WHERE ct."userId" = $2 
                           AND ct."isActive" = true 
                           AND ct."runningBalance" IS NOT NULL 
                         ORDER BY ct."createdAt" DESC 
                         LIMIT 1),
                        0
                    ) as balance
            ),
            transaction_check AS (
                -- Locked, so of several fulfilments racing for one payment only
                -- the first sees the row inactive: the others wait, re-check the
                -- row as the first left it (active, re-keyed) and select nothing,
                -- which makes the rest of this statement a no-op for them. Given
                -- an attempt ($5), only that top-up attempt's row: a later top-up
                -- that reused the key is never selected.
                SELECT * FROM {schema_prefix}"CreditTransaction"
                WHERE "transactionKey" = $1 AND "userId" = $2 AND "isActive" = false
                  AND ($5::text IS NULL OR "metadata"->>'top_up_attempt_id' = $5)
                FOR UPDATE
            ),
            balance_update AS (
                INSERT INTO {schema_prefix}"UserBalance" ("userId", "balance", "updatedAt")
                SELECT 
                    $2::text,
                    user_balance_lock.balance + transaction_check.amount,
                    CURRENT_TIMESTAMP
                FROM user_balance_lock, transaction_check
                ON CONFLICT ("userId") DO UPDATE SET
                    "balance" = EXCLUDED."balance",
                    "updatedAt" = EXCLUDED."updatedAt"
                RETURNING "balance", "updatedAt"
            ),
            transaction_update AS (
                UPDATE {schema_prefix}"CreditTransaction"
                SET "transactionKey" = COALESCE($4, $1),
                    "isActive" = true,
                    "runningBalance" = balance_update.balance,
                    "createdAt" = balance_update."updatedAt",
                    -- The request's key stays, whoever activates the row, so a
                    -- repeat of the request finds it paid.
                    "metadata" = $3::jsonb || jsonb_strip_nulls(jsonb_build_object(
                        'idempotency_key', transaction_check."metadata"->'idempotency_key'
                    ))
                FROM balance_update, transaction_check
                WHERE {schema_prefix}"CreditTransaction"."transactionKey" = transaction_check."transactionKey"
                  AND {schema_prefix}"CreditTransaction"."userId" = transaction_check."userId"
                RETURNING {schema_prefix}"CreditTransaction"."runningBalance"
            )
            SELECT "runningBalance" as balance FROM transaction_update;
            """,
            transaction_key,  # $1
            user_id,  # $2
            dumps(metadata.data),  # $3 - use pre-serialized JSON string for JSONB
            new_transaction_key,  # $4
            attempt_id,  # $5
        )

        if result:
            # UserBalance is already updated by the CTE

            # Clear insufficient funds notification flags when credits are added
            # so user can receive alerts again if they run out in the future.
            if transaction.amount > 0 and transaction.type in [
                CreditTransactionType.GRANT,
                CreditTransactionType.TOP_UP,
            ]:
                from backend.executor.billing import (
                    clear_insufficient_funds_notifications,
                )

                await clear_insufficient_funds_notifications(user_id)

            return result[0]["balance"]

    async def _add_transaction(
        self,
        user_id: str,
        amount: int,
        transaction_type: CreditTransactionType,
        is_active: bool = True,
        transaction_key: str | None = None,
        ceiling_balance: int | None = None,
        fail_insufficient_credits: bool = True,
        floor_balance: int = 0,
        metadata: SafeJson = SafeJson({}),
    ) -> tuple[int, str]:
        """
        Add a new transaction for the user.
        This is the only method that should be used to add a new transaction.

        ATOMIC OPERATION DESIGN DECISION:
        ================================
        This method uses PostgreSQL row-level locking (FOR UPDATE) for atomic credit operations.
        After extensive analysis of concurrency patterns and correctness requirements, we determined
        that the FOR UPDATE approach is necessary despite the latency overhead.

        WHY FOR UPDATE LOCKING IS REQUIRED:
        ----------------------------------
        1. **Data Consistency**: Credit operations must be ACID-compliant. The balance check,
           calculation, and update must be atomic to prevent race conditions where:
           - Multiple spend operations could exceed available balance
           - Lost update problems could occur with concurrent top-ups
           - Refunds could create negative balances incorrectly

        2. **Serializability**: FOR UPDATE ensures operations are serialized at the database level,
           guaranteeing that each transaction sees a consistent view of the balance before applying changes.

        3. **Correctness Over Performance**: Financial operations require absolute correctness.
           The ~10-50ms latency increase from row locking is acceptable for the guarantee that
           no user will ever have an incorrect balance due to race conditions.

        4. **PostgreSQL Optimization**: Modern PostgreSQL versions optimize row locks efficiently.
           The performance cost is minimal compared to the complexity and risk of lock-free approaches.

        ALTERNATIVES CONSIDERED AND REJECTED:
        ------------------------------------
        - **Optimistic Concurrency**: Using version numbers or timestamps would require complex
          retry logic and could still fail under high contention scenarios.
        - **Application-Level Locking**: Redis locks or similar would add network overhead and
          single points of failure while being less reliable than database locks.
        - **Event Sourcing**: Would require complete architectural changes and eventual consistency
          models that don't fit our real-time balance requirements.

        PERFORMANCE CHARACTERISTICS:
        ---------------------------
        - Single user operations: 10-50ms latency (acceptable for financial operations)
        - Concurrent operations on same user: Serialized (prevents data corruption)
        - Concurrent operations on different users: Fully parallel (no blocking)

        This design prioritizes correctness and data integrity over raw performance,
        which is the appropriate choice for a credit/payment system.

        Args:
            user_id (str): The user ID.
            amount (int): The amount of credits to add.
            transaction_type (CreditTransactionType): The type of transaction.
            is_active (bool): Whether the transaction is active or needs to be manually activated through _enable_transaction.
            transaction_key (str | None): The transaction key. Avoids adding transaction if the key already exists.
            ceiling_balance (int | None): The ceiling balance. Avoids adding more credits if the balance is already above the ceiling.
            fail_insufficient_credits (bool): Whether to fail if the user has insufficient credits.
            floor_balance (int): The lowest balance a deduction may leave when insufficient credits fail it.
            metadata (Json): The metadata of the transaction.

        Returns:
            tuple[int, str]: The new balance & the transaction key.
        """
        # Quick validation for ceiling balance to avoid unnecessary database operations
        if ceiling_balance and amount > 0:
            current_balance, _ = await self._get_credits(user_id)
            if current_balance >= ceiling_balance:
                raise ValueError(
                    f"You already have enough balance of ${current_balance / 100}, top-up is not required when you already have at least ${ceiling_balance / 100}"
                )

        # Single unified atomic operation for all transaction types using UserBalance
        try:
            result = await query_raw_with_schema(
                """
                WITH user_balance_lock AS (
                    SELECT 
                        $1::text as userId, 
                        -- CRITICAL: FOR UPDATE lock prevents concurrent modifications to the same user's balance
                        -- This ensures atomic read-modify-write operations and prevents race conditions
                        COALESCE(
                            (SELECT balance FROM {schema_prefix}"UserBalance" WHERE "userId" = $1 FOR UPDATE),
                            -- Fallback: compute balance from transaction history if UserBalance doesn't exist
                            (SELECT COALESCE(ct."runningBalance", 0) 
                             FROM {schema_prefix}"CreditTransaction" ct 
                             WHERE ct."userId" = $1 
                               AND ct."isActive" = true 
                               AND ct."runningBalance" IS NOT NULL 
                             ORDER BY ct."createdAt" DESC 
                             LIMIT 1),
                            0
                        ) as balance
                ),
                balance_update AS (
                    INSERT INTO {schema_prefix}"UserBalance" ("userId", "balance", "updatedAt")
                    SELECT 
                        $1::text,
                        CASE 
                            -- For inactive transactions: Don't update balance
                            WHEN $5::boolean = false THEN user_balance_lock.balance
                            -- For ceiling balance (amount > 0): Apply ceiling
                            WHEN $2 > 0 AND $7::int IS NOT NULL AND user_balance_lock.balance > $7::int - $2 THEN $7::int
                            -- For regular operations: Apply with overflow/underflow protection  
                            WHEN user_balance_lock.balance + $2 > $6::int THEN $6::int
                            WHEN user_balance_lock.balance + $2 < $10::int THEN $10::int
                            ELSE user_balance_lock.balance + $2
                        END,
                        CURRENT_TIMESTAMP
                    FROM user_balance_lock
                    WHERE (
                        $5::boolean = false OR  -- Allow inactive transactions
                        $2 >= 0 OR              -- Allow positive amounts (top-ups, grants)
                        $8::boolean = false OR  -- Allow when insufficient balance check is disabled
                        user_balance_lock.balance + $2 >= $11::int  -- Allow spending only when sufficient balance
                    )
                    ON CONFLICT ("userId") DO UPDATE SET
                        "balance" = EXCLUDED."balance",
                        "updatedAt" = EXCLUDED."updatedAt"
                    RETURNING "balance", "updatedAt"
                ),
                transaction_insert AS (
                    INSERT INTO {schema_prefix}"CreditTransaction" (
                        "userId", "amount", "type", "runningBalance", 
                        "metadata", "isActive", "createdAt", "transactionKey"
                    )
                    SELECT 
                        $1::text,
                        $2::int,
                        $3::text::{schema_prefix}"CreditTransactionType",
                        CASE 
                            -- For inactive transactions: Set runningBalance to original balance (don't apply the change yet)
                            WHEN $5::boolean = false THEN user_balance_lock.balance
                            ELSE COALESCE(balance_update.balance, user_balance_lock.balance)
                        END,
                        $4::jsonb,
                        $5::boolean,
                        COALESCE(balance_update."updatedAt", CURRENT_TIMESTAMP),
                        COALESCE($9, gen_random_uuid()::text)
                    FROM user_balance_lock
                    LEFT JOIN balance_update ON true
                    WHERE (
                        $5::boolean = false OR  -- Allow inactive transactions
                        $2 >= 0 OR              -- Allow positive amounts (top-ups, grants)
                        $8::boolean = false OR  -- Allow when insufficient balance check is disabled
                        user_balance_lock.balance + $2 >= $11::int  -- Allow spending only when sufficient balance
                    )
                    RETURNING "runningBalance", "transactionKey"
                )
                SELECT "runningBalance" as balance, "transactionKey" FROM transaction_insert;
                """,
                user_id,  # $1
                amount,  # $2
                transaction_type.value,  # $3
                dumps(metadata.data),  # $4 - use pre-serialized JSON string for JSONB
                is_active,  # $5
                POSTGRES_INT_MAX,  # $6 - overflow protection
                ceiling_balance,  # $7 - ceiling balance (nullable)
                fail_insufficient_credits,  # $8 - check balance for spending
                transaction_key,  # $9 - transaction key (nullable)
                POSTGRES_INT_MIN,  # $10 - underflow protection
                floor_balance,  # $11 - lowest balance a checked deduction may leave
            )
        except DataError as e:
            # A key already in the ledger, raised as the UniqueViolationError
            # its callers handle. Told by its SQLSTATE: the message is in the
            # server's language, and can quote the row's own values.
            if sqlstate(e) != UNIQUE_VIOLATION:
                raise
            raise UniqueViolationError(
                {"error": str(e), "user_facing_error": {}}
            ) from e

        if result:
            new_balance, tx_key = result[0]["balance"], result[0]["transactionKey"]
            # UserBalance is already updated by the CTE

            # Clear insufficient funds notification flags when credits are added
            # so user can receive alerts again if they run out in the future.
            if (
                amount > 0
                and is_active
                and transaction_type
                in [CreditTransactionType.GRANT, CreditTransactionType.TOP_UP]
            ):
                # Lazy import to avoid circular dependency with executor.manager
                from backend.executor.billing import (
                    clear_insufficient_funds_notifications,
                )

                await clear_insufficient_funds_notifications(user_id)

            return new_balance, tx_key

        # If no result, either user doesn't exist or insufficient balance
        user = await User.prisma().find_unique(where={"id": user_id})
        if not user:
            raise ValueError(f"User {user_id} not found")

        # Must be insufficient balance for spending operation
        if amount < 0 and fail_insufficient_credits:
            current_balance, _ = await self._get_credits(user_id)
            raise InsufficientBalanceError(
                message=f"Insufficient balance of ${current_balance / 100}, where this will cost ${abs(amount) / 100}",
                user_id=user_id,
                balance=current_balance,
                amount=amount,
            )

        # Unexpected case
        raise ValueError(f"Transaction failed for user {user_id}, amount {amount}")


class UserCredit(UserCreditBase):
    def __init__(self, billing_user_id: str | None = None):
        self.billing_user_id = billing_user_id

    def _billing_user(self, user_id: str) -> str:
        return self.billing_user_id or user_id

    async def create_billing_portal_session(self, user_id: str) -> str | None:
        return await super().create_billing_portal_session(self._billing_user(user_id))

    async def _send_refund_notification(
        self,
        kind: Literal["request", "processed"],
        user: AppUser,
        transaction_id: str,
        refund_request_id: str,
        reason: str,
        amount_cents: int,
        balance_cents: int,
    ) -> NotificationResult:
        """Internal mail to the refunds team. The amount leads, because it is
        what the person on call triages by, and every timestamp is absolute —
        the email is read hours later. Whether the queue took it; a refused
        one is reported in the result, not raised."""
        now = datetime.now(tz=timezone.utc)
        stamp = f"{now.day} {now.strftime('%b %Y')} at {now.strftime('%H:%M')} UTC"
        return await queue_notification_async(
            NotificationEventModel[OpsData](
                user_id=user.id,
                type=NotificationType.OPS,
                data=OpsData(
                    kind=kind,
                    user_name=user.name or "AutoGPT Platform User",
                    user_email=user.email,
                    user_id=user.id,
                    transaction_id=transaction_id,
                    refund_request_id=refund_request_id,
                    amount_cents=amount_cents,
                    balance_cents=balance_cents,
                    reason=reason,
                    recipient=settings.config.refund_notification_email,
                    stripe_url=(
                        f"https://dashboard.stripe.com/payments/{transaction_id}"
                    ),
                    admin_url=(
                        f"{settings.config.admin_panel_base_url}/refunds/"
                        f"{refund_request_id}"
                    ),
                    age_label=stamp if kind == "request" else None,
                    requested_at_label=stamp if kind == "request" else None,
                    processed_at_label=stamp if kind == "processed" else None,
                ),
            )
        )

    async def spend_credits(
        self,
        user_id: str,
        cost: int,
        metadata: UsageTransactionMetadata,
        fail_insufficient_credits: bool = True,
        transaction_key: str | None = None,
    ) -> int:
        user_id = self._billing_user(user_id)
        if cost == 0:
            return 0

        try:
            balance, spend_key = await self._add_transaction(
                user_id=user_id,
                amount=-cost,
                transaction_type=CreditTransactionType.USAGE,
                metadata=SafeJson(metadata.model_dump()),
                fail_insufficient_credits=fail_insufficient_credits,
                transaction_key=transaction_key,
            )
        except (UniqueViolationError, InsufficientBalanceError):
            # The debit and its row are one statement, so a key already in
            # the ledger rolls this one back. A balance the first send spent
            # down refuses this one instead.
            spent = await self._balance_left_by(user_id, transaction_key, cost)
            if spent is None:
                raise
            # An earlier send of this spend made it, and its answer was lost:
            # it isn't debited, or topped up, again.
            return spent

        # The debit is committed, so nothing after it may fail the call: the
        # database manager's client retries a failed spend, debiting it again.
        async def top_up() -> None:
            try:
                await self._auto_top_up_after_spend(
                    user_id, balance, metadata, spend_key
                )
            except Exception:
                logger.exception(
                    f"Auto top-up check failed for user {user_id}, balance: {balance}"
                )

        # A top-up can charge a card: in a checked write it waits until the
        # write's barrier has let go, so its bounds never cut it off.
        await after_the_check(top_up)
        return balance

    async def _balance_left_by(
        self, user_id: str, transaction_key: str | None, cost: int
    ) -> int | None:
        """The balance the spend of *cost* keyed *transaction_key* left, when
        the ledger has it; None when it doesn't, or for no key.

        Raises:
            ValueError: the ledger's row under the key is another charge: a
                resend must match the charge it repeats, so this one is
                neither answered as made nor made.
        """
        if transaction_key is None:
            return None
        spent = await CreditTransaction.prisma().find_unique(
            where={
                "creditTransactionIdentifier": {
                    "transactionKey": transaction_key,
                    "userId": user_id,
                }
            }
        )
        if spent is None:
            return None
        if not repeats_the_charge(spent, cost):
            raise ValueError(
                f"Spend key {transaction_key} already names another charge on "
                f"user {user_id}'s ledger"
            )
        if spent.runningBalance is None:
            # Defensive: the statement that writes a keyed spend's row
            # records its balance, so none is expected without one.
            return (await self._get_credits(user_id))[0]
        return spent.runningBalance

    async def _auto_top_up_after_spend(
        self,
        user_id: str,
        balance: int,
        metadata: UsageTransactionMetadata,
        spend_key: str,
    ) -> None:
        """Top the user up if the spend keyed *spend_key* left *balance* below
        their threshold.

        One charge at a time per user, saves of the settings included: the
        balance only rises once the card has paid, so runs spending together
        would each see the low one and charge. When the lock can't be had, the
        next spend tries again."""
        auto_top_up = await get_auto_top_up(user_id)
        if not _is_under(auto_top_up, balance):
            return
        # Looked for before the lock too, or each later spend of a run whose
        # top-up failed would wait for it.
        if await _has_tried_to_top_up(user_id, metadata):
            return
        async with auto_top_up_setup_lock(user_id, _RUN_LOCK_WAIT_SECONDS) as state:
            if state != "held":
                return
            try:
                await self._top_up_after_spend(user_id, spend_key, metadata)
            except Exception as e:
                # Failed top-up is not critical, we can move on.
                logger.error(
                    f"Auto top-up failed for user {user_id}, balance: {balance}, amount: {auto_top_up.amount}, error: {e}"
                )

    async def _top_up_after_spend(
        self, user_id: str, spend_key: str, metadata: UsageTransactionMetadata
    ) -> None:
        """Under the user's lock: charge, unless the spend is answered already,
        by a top-up credited since or one the card had paid for, or may be by
        a payment nobody has confirmed yet."""
        # The settings may have changed, or been switched off, meanwhile.
        auto_top_up = await get_auto_top_up(user_id)
        if not _is_under(auto_top_up, await self.get_credits(user_id)):
            return
        await self.finish_paid_top_ups(user_id)
        # Dated by its own row: a top-up credited between the spend and this
        # look at it answers it, and one credited before it doesn't.
        spend = await CreditTransaction.prisma().find_unique_or_raise(
            where={
                "creditTransactionIdentifier": {
                    "transactionKey": spend_key,
                    "userId": user_id,
                }
            }
        )
        answered = await self.topped_up_since(user_id, spend.createdAt)
        if answered or await self.awaits_confirmation(user_id):
            return
        await self._top_up_credits(
            user_id=user_id,
            amount=auto_top_up.amount,
            key=_auto_top_up_key(user_id, metadata),
            ceiling_balance=auto_top_up.threshold,
            top_up_type=TopUpType.AUTO,
            idempotency_key=uuid4().hex,
        )

    async def top_up_credits(
        self,
        user_id: str,
        amount: int,
        organization_id: str | None = None,
        idempotency_key: str | None = None,
        top_up_type: TopUpType = TopUpType.UNCATEGORIZED,
    ):
        user_id = self._billing_user(user_id)
        await self._top_up_credits(
            user_id=user_id,
            amount=amount,
            top_up_type=top_up_type,
            idempotency_key=idempotency_key,
        )

    async def finish_paid_top_ups(self, user_id: str) -> None:
        # It activates through this class.
        from backend.data.top_up_reconciliation import finish_paid_top_ups_of

        await finish_paid_top_ups_of(self._billing_user(user_id))

    async def topped_up_since(self, user_id: str, moment: datetime) -> bool:
        # Activation dates the row, so this is when it was credited.
        credited = await CreditTransaction.prisma().find_first(
            where={
                "userId": self._billing_user(user_id),
                "type": CreditTransactionType.TOP_UP,
                "isActive": True,
                # The ledger keeps milliseconds, so one of the same counts.
                "createdAt": {"gte": moment},
            }
        )
        return credited is not None

    async def awaits_confirmation(self, user_id: str) -> bool:
        return await _awaits_confirmation(self._billing_user(user_id))

    async def grant_credits(
        self,
        user_id: str,
        amount: int,
        reason: str,
        transaction_key: str | None = None,
    ) -> int:
        user_id = self._billing_user(user_id)
        if amount < 0:
            raise ValueError(f"Grant amount must not be negative: {amount}")
        try:
            balance, _ = await self._add_transaction(
                user_id=user_id,
                amount=amount,
                transaction_type=CreditTransactionType.GRANT,
                transaction_key=transaction_key,
                metadata=SafeJson({"reason": reason}),
            )
        except UniqueViolationError:
            # Idempotent: another request with the same transaction_key already
            # granted this — return the current balance without double-crediting.
            balance, _ = await self._get_credits(user_id)
        return balance

    async def onboarding_reward(
        self, user_id: str, credits: int, step: "OnboardingStep"
    ):
        user_id = self._billing_user(user_id)
        try:
            await self._add_transaction(
                user_id=user_id,
                amount=credits,
                transaction_type=CreditTransactionType.GRANT,
                transaction_key=f"REWARD-{user_id}-{step}",
                metadata=SafeJson(
                    {"reason": f"Reward for completing {step} onboarding step."}
                ),
            )
            return True
        except UniqueViolationError:
            # User already received this reward
            return False

    async def top_up_refund(
        self, user_id: str, transaction_key: str, metadata: dict[str, str]
    ) -> int:
        user_id = self._billing_user(user_id)
        transaction = await CreditTransaction.prisma().find_first(
            where={
                "transactionKey": transaction_key,
                "userId": user_id,
                "isActive": True,
                "type": CreditTransactionType.TOP_UP,
            }
        )
        if transaction is None:
            raise NotFoundError(f"Top-up {transaction_key} not found")
        amount = transaction.amount
        refund_key_format = settings.config.refund_request_time_key_format
        refund_key = f"{transaction.createdAt.strftime(refund_key_format)}-{user_id}"

        try:
            refund_request = await CreditRefundRequest.prisma().create(
                data=CreditRefundRequestCreateInput(
                    id=refund_key,
                    transactionKey=transaction_key,
                    userId=user_id,
                    amount=amount,
                    reason=metadata.get("reason", ""),
                    status=CreditRefundRequestStatus.PENDING,
                    result="The refund request is under review.",
                )
            )
        except UniqueViolationError:
            raise ValueError(
                "Unable to request a refund for this transaction, the request of the top-up transaction within the same week has already been made."
            )

        # One locked step approves and deducts; the webhook only names the refund.
        hold_key = _refund_hold_key(transaction_key)
        try:
            await self._add_transaction(
                user_id=user_id,
                amount=-amount,
                transaction_type=CreditTransactionType.REFUND,
                transaction_key=hold_key,
                floor_balance=-settings.config.refund_credit_tolerance_threshold,
                metadata=SafeJson({"refund_request_id": refund_request.id}),
            )
        except InsufficientBalanceError as e:
            user_data = await get_user_by_id(user_id)
            await self._send_refund_notification(
                kind="request",
                user=user_data,
                transaction_id=transaction_key,
                refund_request_id=refund_request.id,
                reason=refund_request.reason,
                amount_cents=amount,
                balance_cents=int(e.balance),
            )
            return 0  # Register the refund request for manual approval.

        try:
            refund = await stripe_call(
                stripe.Refund.create_async,
                payment_intent=transaction_key,
                metadata=metadata,
            )
        except Exception:
            # No money went back, unless the webhook has already settled the hold.
            if await self._settle_refund_hold(
                user_id,
                transaction_key,
                f"{hold_key}-FAILED",
                SafeJson({"refund_request_id": refund_request.id}),
            ):
                await self._add_transaction(
                    user_id=user_id,
                    amount=amount,
                    transaction_type=CreditTransactionType.REFUND,
                    transaction_key=f"{hold_key}-RETURNED",
                    metadata=SafeJson({"reason": "Refund failed, credits returned."}),
                )
            raise
        return refund.amount

    async def deduct_credits(self, request: stripe.Refund | stripe.Dispute):
        if isinstance(request, stripe.Refund) and request.status != "succeeded":
            logger.warning(
                f"Skip processing refund #{request.id} with status {request.status}"
            )
            return

        if isinstance(request, stripe.Dispute) and request.status != "lost":
            # Nothing to take, but a paid top-up never activated is now owed.
            if request.payment_intent:
                await self._settle_unactivated_top_up(request)
            await _report_won_after_its_take(request)
            logger.warning(
                f"Skip processing dispute #{request.id} with status {request.status}"
            )
            return

        transaction = await self._find_top_up(request)
        if not transaction or await _top_up_of_an_erased_account(transaction, request):
            return
        # Stripe counts cents of the charge, which can differ from the credits granted.
        credits = _top_up_credits_for_cents(transaction, request.amount)
        if request.amount <= 0 or credits > transaction.amount:
            raise AssertionError(
                f"Invalid amount to deduct ${request.amount / 100} from ${transaction.amount / 100} top-up"
            )

        if isinstance(request, stripe.Refund) and await self._settle_refund_hold(
            transaction.userId,
            transaction.transactionKey,
            request.id,
            SafeJson(request),
        ):
            await self._return_unheld(transaction, request.id, credits)
            balance = await self.get_credits(transaction.userId)
        else:
            try:
                balance, _ = await self._add_transaction(
                    user_id=transaction.userId,
                    amount=-credits,
                    transaction_type=CreditTransactionType.REFUND,
                    transaction_key=request.id,
                    metadata=SafeJson(request),
                    fail_insufficient_credits=False,
                )
            except UniqueViolationError:
                # Taken already: on approval, when a chargeback opened, or by an
                # earlier delivery, which may have settled a hold without
                # returning its surplus.
                if isinstance(request, stripe.Refund):
                    await self._return_unheld(transaction, request.id, credits)
                balance = await self.get_credits(transaction.userId)

        # Update the result of the refund request if it exists.
        await CreditRefundRequest.prisma().update_many(
            where={
                "userId": transaction.userId,
                "transactionKey": transaction.transactionKey,
            },
            data={
                "amount": credits,
                "status": CreditRefundRequestStatus.APPROVED,
                "result": "The refund request has been approved, the amount will be credited back to your account.",
            },
        )
        # One notice a refund or dispute, marked only once the queue took it:
        # a refused one fails this delivery, so the next sends it; a stop
        # after the send only repeats it.
        if await notice_sent(request.id):
            return
        user_data = await get_user_by_id(transaction.userId)
        queued = await self._send_refund_notification(
            kind="processed",
            user=user_data,
            transaction_id=transaction.transactionKey,
            refund_request_id=request.id,
            reason=str(request.reason or ""),
            amount_cents=transaction.amount,
            balance_cents=balance,
        )
        if not queued.success:
            raise RuntimeError(f"Refund notice for {request.id} was not queued")
        await remember_notice(request.id)

    async def handle_dispute(self, dispute: stripe.Dispute):
        transaction = await self._find_top_up(dispute)
        if not transaction or await _top_up_of_an_erased_account(transaction, dispute):
            return
        # Read after the lookup, which may have settled the top-up on its own
        # read: this one is never the older of the two.
        dispute = await current_dispute(dispute)
        if not str(dispute.status).endswith("needs_response"):
            # No longer ours to answer; its closing event settles the credits.
            # A take this delivery made after a won close ran is reported here:
            # that close saw no take to report.
            await _report_won_after_its_take(dispute)
            logger.warning(
                f"Not answering dispute {dispute.id} ({dispute.status}): it no"
                " longer waits for a response"
            )
            return
        user_id = transaction.userId
        amount = dispute.amount
        credits = _top_up_credits_for_cents(transaction, amount)
        floor = settings.config.refund_credit_tolerance_threshold

        # If the user has enough balance, let them win the dispute. A chargeback's
        # credits are taken now: `deduct_credits` only runs once it has closed.
        if dispute.status.startswith("warning_"):
            # An inquiry is not a chargeback; its credits go only if it is lost.
            accepted = await self.get_credits(user_id) - credits >= floor
        else:
            try:
                await self._add_transaction(
                    user_id=user_id,
                    amount=-credits,
                    transaction_type=CreditTransactionType.REFUND,
                    transaction_key=dispute.id,
                    floor_balance=floor,
                    metadata=SafeJson(dispute),
                )
            except InsufficientBalanceError:
                # A repeat delivery finds its own take, at any balance.
                accepted = (
                    await CreditTransaction.prisma().find_first(
                        where={"transactionKey": dispute.id, "userId": user_id}
                    )
                    is not None
                )
            except UniqueViolationError:
                accepted = True  # A repeat delivery: the credits are taken already.
            else:
                accepted = True
        if accepted:
            logger.warning(f"Accepting dispute from {user_id} for ${amount / 100}")
            dispute.close()
            return

        logger.warning(
            f"Adding extra info for dispute from {user_id} for ${amount / 100}"
        )
        # Retrieve recent transaction rows directly from prisma to preserve
        # per-row runningBalance in the dispute evidence narrative.
        dispute_transactions = await CreditTransaction.prisma().find_many(
            where={"userId": user_id, "isActive": True},
            order={"createdAt": "desc"},
        )
        user = await get_user_by_id(user_id)

        # Build a comprehensive explanation message that includes:
        # - Confirmation that the top-up transaction was processed and credits were applied.
        # - A summary of recent transaction history.
        # - An explanation that the funds were used to render the agreed service.
        evidence_text = (
            f"The top-up transaction of ${transaction.amount / 100:.2f} was processed successfully, and the corresponding credits "
            "were applied to the user’s account. Our records confirm that the funds were utilized for the intended services. "
            "Below is a summary of recent transaction activity:\n"
        )
        for t in dispute_transactions:
            if t.transactionKey == transaction.transactionKey:
                additional_comment = (
                    " [This top-up transaction is the subject of the dispute]."
                )
            else:
                additional_comment = ""

            tx_time = t.createdAt.replace(tzinfo=timezone.utc)
            running_balance = t.runningBalance or 0
            evidence_text += (
                f"- {t.type} Transaction: Amount ${t.amount / 100:.2f} on {tx_time.isoformat()}, "
                f"resulting balance ${running_balance / 100:.2f}{additional_comment}\n"
            )
        evidence_text += (
            "\nThis evidence demonstrates that the transaction was authorized and that the charged amount was used to render the service as agreed."
            "\nAdditionally, we provide an automated refund functionality, so the user could have used it if they were not satisfied with the service. "
        )
        evidence: stripe.params.DisputeModifyParamsEvidence = {
            "product_description": "AutoGPT Platform Credits",
            "customer_email_address": user.email,
            "uncategorized_text": evidence_text[:20000],
        }
        await stripe_call(stripe.Dispute.modify_async, dispute.id, evidence=evidence)

    async def _settle_refund_hold(
        self,
        user_id: str,
        payment_intent: str,
        new_transaction_key: str,
        metadata: SafeJson,
    ) -> bool:
        """Rename the credits `top_up_refund` holds for a refund of `payment_intent`.
        Matched by payment intent alone: a refund's cents need not equal the credits."""
        renamed = await CreditTransaction.prisma().update_many(
            where={
                "transactionKey": _refund_hold_key(payment_intent),
                "userId": user_id,
            },
            data={"transactionKey": new_transaction_key, "metadata": metadata},
        )
        return renamed > 0

    async def _return_unheld(
        self, top_up: CreditTransaction, refund_id: str, credits: int
    ) -> None:
        """Give back, once, what a settled hold took beyond its refund's credits."""
        if credits >= top_up.amount:
            return
        settled = await CreditTransaction.prisma().find_first(
            where={"transactionKey": refund_id, "userId": top_up.userId}
        )
        if settled is None or settled.amount != -top_up.amount:
            return  # Deducted directly at the refund's own size: nothing was held.
        try:
            await self._add_transaction(
                user_id=top_up.userId,
                amount=top_up.amount - credits,
                transaction_type=CreditTransactionType.REFUND,
                transaction_key=f"{refund_id}-UNHELD",
                metadata=SafeJson({"reason": "Held more than this refund paid back."}),
            )
        except UniqueViolationError:
            pass

    async def _find_top_up(
        self, request: stripe.Refund | stripe.Dispute
    ) -> CreditTransaction | None:
        active_top_up: CreditTransactionWhereInput = {
            "transactionKey": str(request.payment_intent),
            "isActive": True,
            "type": CreditTransactionType.TOP_UP,
        }
        transaction = await CreditTransaction.prisma().find_first(where=active_top_up)
        if transaction:
            return transaction
        if request.payment_intent and await self._settle_unactivated_top_up(request):
            # None when the top-up was closed without credits.
            return await CreditTransaction.prisma().find_first(where=active_top_up)
        # A Checkout top-up stays keyed by its session until fulfilled, so a miss
        # raises (Stripe retries) unless the payment cannot have bought credits.
        if not request.payment_intent or not await self._paid_invoice_without_credits(
            str(request.payment_intent)
        ):
            raise RuntimeError(
                f"No active top-up matches {request.id} (payment intent "
                f"{request.payment_intent}); retrying until one is fulfilled"
            )
        # A dispute is a chargeback someone must answer in Stripe; only ERROR reaches Sentry.
        log = logger.error if isinstance(request, stripe.Dispute) else logger.warning
        log(
            f"Ignoring {request.id} (${request.amount / 100:.2f}): payment intent "
            f"{request.payment_intent} paid a subscription invoice, which grants no credits"
        )
        return None

    async def _settle_unactivated_top_up(
        self, request: stripe.Refund | stripe.Dispute
    ) -> bool:
        """Settle *request* against a paid top-up whose credits were never
        activated. Its credits follow the money (`dispute_rule`): a refund, an
        inquiry or a won chargeback activates it, then the existing handling
        runs as for any top-up; a chargeback for part of the payment also takes
        that part; one for all of it closes the top-up without credits and is
        accepted. A dispute is ruled on as Stripe has it now. True when the
        payment was such a top-up."""
        payment_intent_id = str(request.payment_intent)
        top_up = await unactivated_top_up(payment_intent_id)
        # Read after the row on purpose: a delivery can arrive after the
        # dispute moved on, and the row may move while this one is read.
        current = (
            await current_dispute(request)
            if isinstance(request, stripe.Dispute)
            else request
        )
        if top_up is None:
            return await self._settled_before(current, payment_intent_id)
        rule = (
            DisputeRule.ACTIVATE
            if isinstance(current, stripe.Refund)
            else dispute_rule(current, top_up.payment_intent.amount)
        )
        if top_up.account_erased:
            rule = DisputeRule.CLOSE  # Nobody is left to credit.
        if rule == DisputeRule.WAIT:
            return True
        if rule == DisputeRule.CLOSE:
            # False when it was activated first: handled as for any top-up.
            closed = await close_unactivated_top_up(top_up, current.id)
            if closed and isinstance(current, stripe.Dispute):
                await accept_open_dispute(current)
            return True
        activated = await self.activate_paid_top_up(
            top_up.transaction.userId,
            top_up.transaction.transactionKey,
            top_up.payment_intent,
        )
        if rule == DisputeRule.ACTIVATE_AND_TAKE and isinstance(
            current, stripe.Dispute
        ):
            # Nothing activated and closed without credits: a close won, so
            # there is nothing to take. Active already: the take is still owed.
            if activated is None and await self._settled_before(
                current, payment_intent_id
            ):
                return True
            await self._take_disputed_credits(top_up.transaction.userId, current)
        return True

    async def _settled_before(
        self, request: stripe.Refund | stripe.Dispute, payment_intent_id: str
    ) -> bool:
        """Whether *payment_intent_id*'s top-up was closed without credits
        earlier; a dispute still waiting for us is then accepted."""
        if not await closed_without_credits(payment_intent_id):
            return False
        if isinstance(request, stripe.Dispute):
            if request.status == "won":
                # Our close is irreversible, so this needs a person.
                logger.error(
                    f"Dispute {request.id} of payment {payment_intent_id} was won,"
                    " but its top-up was closed without credits; settle it by hand"
                )
            await accept_open_dispute(request)
        return True

    async def _take_disputed_credits(self, user_id: str, dispute: stripe.Dispute):
        """Take, once, the credits a chargeback for part of a top-up took back,
        under the dispute's id, which the dispute handling then finds as its
        own and accepts. No floor: the top-up was inactive when the dispute
        arrived, so that part is conceded whatever the balance."""
        try:
            await self._add_transaction(
                user_id=user_id,
                amount=-dispute.amount,
                transaction_type=CreditTransactionType.REFUND,
                transaction_key=dispute.id,
                metadata=SafeJson(dispute),
                fail_insufficient_credits=False,
            )
        except UniqueViolationError:
            pass  # Taken already, by an earlier delivery.

    async def _paid_invoice_without_credits(self, payment_intent_id: str) -> bool:
        # With the grant on, a paid subscription invoice buys credits too.
        if settings.config.enable_subscription_credit_grant:
            return False
        # Pinned: 2025-03-31.basil dropped PaymentIntent.invoice for InvoicePayment.
        payment_intent = await stripe_call(
            stripe.PaymentIntent.retrieve_async,
            payment_intent_id,
            stripe_version="2025-02-24.acacia",
        )
        return bool(stripe_dict(payment_intent).get("invoice"))

    async def _top_up_credits(
        self,
        user_id: str,
        amount: int,
        key: str | None = None,
        ceiling_balance: int | None = None,
        top_up_type: TopUpType = TopUpType.UNCATEGORIZED,
        metadata: dict | None = None,
        idempotency_key: str | None = None,
    ):
        # A request that already paid returns as it did then. Callers that can
        # send the same request twice serialize on it first (the auto top-up
        # save holds a per-user lock), so a duplicate sees the credited row.
        if idempotency_key is not None and await _top_up_credited_for_request(
            user_id, idempotency_key, amount
        ):
            return

        # init metadata, without sharing it with the world
        metadata = metadata or {}
        if idempotency_key is not None:
            metadata["idempotency_key"] = idempotency_key
        if not metadata.get("reason"):
            match top_up_type:
                case TopUpType.MANUAL:
                    metadata["reason"] = {"reason": f"Top up credits for {user_id}"}
                case TopUpType.AUTO:
                    metadata["reason"] = {
                        "reason": f"Auto top up credits for {user_id}"
                    }
                case _:
                    metadata["reason"] = {
                        "reason": f"Top up reason unknown for {user_id}"
                    }
        # One per top-up, in its transaction and in its charge, so its payment
        # names it even once a later top-up reuses the key. A repeat of a request
        # is an attempt of its own too: a payment that comes through for the
        # earlier one after all then still finds its transaction to credit.
        attempt_id = str(uuid4())
        metadata[ATTEMPT_ID_METADATA] = attempt_id

        if amount < 0:
            raise ValueError(f"Top up amount must not be negative: {amount}")

        if key is not None and (
            await CreditTransaction.prisma().find_first(
                where={"transactionKey": key, "userId": user_id}
            )
        ):
            raise ValueError(f"Transaction key {key} already exists for user {user_id}")

        if amount == 0:
            transaction_type = CreditTransactionType.CARD_CHECK
        else:
            transaction_type = CreditTransactionType.TOP_UP

        _, transaction_key = await self._add_transaction(
            user_id=user_id,
            amount=amount,
            transaction_type=transaction_type,
            is_active=False,
            transaction_key=key,
            ceiling_balance=ceiling_balance,
            metadata=(SafeJson(metadata)),
        )

        try:
            customer_id = await get_stripe_customer_id(user_id)
            payment_methods = await stripe_call(
                stripe.PaymentMethod.list_async, customer=customer_id, type="card"
            )
        except stripe.StripeError as e:
            # No card was reached, so a later request needn't wait for this one.
            await mark_not_charged(transaction_key, user_id, attempt_id)
            if idempotency_key is None:
                raise
            raise NothingCharged(str(e)) from e
        if not payment_methods:
            await mark_not_charged(transaction_key, user_id, attempt_id)
            raise ValueError("No payment method found, please add it on the platform.")

        successful_transaction = None
        new_transaction_key = None
        charged: stripe.PaymentIntent | None = None
        declined: stripe.CardError | None = None
        needs_authentication = False
        # A payment left processing, or waiting for its customer, may still go
        # through, so the top-up can't be called one that charged nothing.
        may_still_go_through = False
        for payment_method in payment_methods:
            # Stripe raises a decline rather than returning a failed intent, so
            # catch it here or the first declined card stops the other cards
            # from being tried.
            try:
                if transaction_type == CreditTransactionType.CARD_CHECK:
                    setup_intent = await stripe_call(
                        stripe.SetupIntent.create_async,
                        customer=customer_id,
                        usage="off_session",
                        confirm=True,
                        payment_method=payment_method.id,
                        automatic_payment_methods={
                            "enabled": True,
                            "allow_redirects": "never",
                        },
                    )
                    if setup_intent.status == "succeeded":
                        successful_transaction = SafeJson(
                            {"setup_intent": setup_intent}
                        )
                        new_transaction_key = setup_intent.id
                        break
                    # A card check on a 3D Secure card comes back this way
                    # instead of raising.
                    if setup_intent.status == "requires_action":
                        needs_authentication = True
                else:
                    payment_intent = await stripe_call(
                        stripe.PaymentIntent.create_async,
                        amount=amount,
                        currency="usd",
                        description="AutoGPT Platform Credits",
                        customer=customer_id,
                        off_session=True,
                        confirm=True,
                        payment_method=payment_method.id,
                        automatic_payment_methods={
                            "enabled": True,
                            "allow_redirects": "never",
                        },
                        # What the payment is for, kept by Stripe even if the
                        # transaction is never activated (top_up_reconciliation).
                        metadata=top_up_payment_metadata(
                            transaction_key, user_id, top_up_type, attempt_id
                        ),
                        **_one_request(idempotency_key, attempt_id, payment_method.id),
                    )
                    if payment_intent.status == "succeeded":
                        successful_transaction = SafeJson(
                            {"payment_intent": payment_intent}
                        )
                        new_transaction_key = payment_intent.id
                        charged = payment_intent
                        break
                    may_still_go_through = True
            except (StripeNotAsked, *REFUSED_UNDONE) as e:
                logger.error(
                    f"No top-up charge for user {user_id}: {type(e).__name__}"
                    f" (code {e.code})"
                )
                # Without a request's key the SDK retries by itself, and an
                # earlier try may have charged.
                if idempotency_key is None:
                    raise
                if may_still_go_through:
                    raise stripe.APIConnectionError(str(e)) from e
                await mark_not_charged(transaction_key, user_id, attempt_id)
                raise NothingCharged(str(e)) from e
            except stripe.CardError as e:
                logger.warning(
                    f"Card {payment_method.id} declined on top-up for user "
                    f"{user_id}: code={e.code}, "
                    f"decline_code={e.error.decline_code if e.error else None}"
                )
                declined = e
                # An automatic top-up runs with nobody there and nothing
                # backing off, so trying every card would multiply declined
                # off-session charges, which issuers and Radar hold against us.
                if top_up_type == TopUpType.AUTO:
                    break

        if not successful_transaction:
            if not may_still_go_through:
                # Every card declined, so nothing was charged.
                await mark_not_charged(transaction_key, user_id, attempt_id)
            if declined is not None:
                raise CardDeclinedError(
                    declined.user_message or "Your card was declined.",
                    needs_authentication=requires_authentication(declined),
                )
            if needs_authentication:
                raise CardDeclinedError(
                    "Your card was declined.", needs_authentication=True
                )
            raise ValueError(
                f"Out of {len(payment_methods)} payment methods tried, none is supported"
            )

        try:
            activation = await self._enable_transaction(
                transaction_key=transaction_key,
                new_transaction_key=new_transaction_key,
                user_id=user_id,
                metadata=successful_transaction,
                attempt_id=attempt_id,
            )
        except Exception as error:
            # The card was charged, so the credits are owed: reported once,
            # for the reconciliation job to finish. A card check charged nothing.
            if charged is not None:
                await alert_activation_not_confirmed(
                    transaction_key, str(charged.id), amount, top_up_type, error
                )
            raise
        # ``_enable_transaction`` returns None when the transaction is missing
        # or already active — skip the conversion event in that no-op case so
        # webhook/retry replays don't double-emit.
        if activation is not None and amount > 0:
            _track_billing_event(
                PostHogEvent.TOPUP_COMPLETED,
                user_id,
                {
                    "amount_credits": amount,
                    "top_up_type": top_up_type.value,
                    "amount_cents": charged.amount if charged else None,
                    "currency": charged.currency if charged else None,
                },
            )

    async def top_up_intent(
        self,
        user_id: str,
        amount: int,
        datafast_visitor_id: str | None = None,
        datafast_session_id: str | None = None,
    ) -> str:
        user_id = self._billing_user(user_id)
        if amount < 500 or amount % 100 != 0:
            raise ValueError(
                f"Top up amount must be at least 500 credits and multiple of 100 but is {amount}"
            )
        if amount > MAX_TOP_UP_AMOUNT:
            raise ValueError(
                f"Top up amount must be at most ${MAX_TOP_UP_AMOUNT // 100:,} but is ${amount // 100:,}"
            )

        # Past the auth cache, before a Stripe customer is made: closing
        # expires the open Checkouts, and a closed account must get none.
        await refuse_closed_account(user_id)

        # Resolve the Stripe Product ID from LD; when unset (default), keep the
        # legacy inline product_data path (Stripe creates an ephemeral product
        # per Checkout). When set, reference the canonical Product so all
        # top-ups group under one entity in Stripe Dashboard reporting; the
        # amount stays dynamic via unit_amount.
        topup_product_id = await get_feature_flag_value(
            Flag.STRIPE_PRODUCT_ID_TOPUP.value, user_id, default=None
        )
        line_items: list[stripe.params.checkout.SessionCreateParamsLineItem] = (
            [
                {
                    "price_data": {
                        "currency": "usd",
                        "product": topup_product_id,
                        "unit_amount": amount,
                    },
                    "quantity": 1,
                }
            ]
            if isinstance(topup_product_id, str) and topup_product_id
            else [
                {
                    "price_data": {
                        "currency": "usd",
                        "product_data": {"name": "AutoGPT Platform Credits"},
                        "unit_amount": amount,
                    },
                    "quantity": 1,
                }
            ]
        )

        # Create checkout session
        # https://docs.stripe.com/checkout/quickstart?client=react
        # unit_amount param is always in the smallest currency unit (so cents for usd)
        # which is equal to amount of credits
        checkout_session = await stripe_call(
            stripe.checkout.Session.create_async,
            customer=await get_stripe_customer_id(user_id),
            line_items=line_items,
            mode="payment",
            ui_mode="hosted_page",
            payment_intent_data={"setup_future_usage": "off_session"},
            saved_payment_method_options={"payment_method_save": "enabled"},
            # {CHECKOUT_SESSION_ID} is filled by Stripe; the return page uses
            # it as the Google Ads dedup key so a refresh can't count twice.
            success_url=base_url
            + "/settings/billing?topup=success&session_id={CHECKOUT_SESSION_ID}",
            cancel_url=base_url + "/settings/billing?topup=cancel",
            allow_promotion_codes=True,
            automatic_tax={"enabled": True},
            billing_address_collection="auto",
            customer_update={"address": "auto"},
            metadata=_datafast_metadata(datafast_visitor_id, datafast_session_id),
        )
        await expire_if_account_closed(user_id, checkout_session.id)

        await self._add_transaction(
            user_id=user_id,
            amount=amount,
            transaction_type=CreditTransactionType.TOP_UP,
            transaction_key=checkout_session.id,
            is_active=False,
            metadata=SafeJson(checkout_session),
        )

        return checkout_session.url or ""

    # https://docs.stripe.com/checkout/fulfillment
    async def fulfill_checkout(
        self, *, session_id: str | None = None, user_id: str | None = None
    ):
        if user_id is not None:
            user_id = self._billing_user(user_id)
        if (not session_id and not user_id) or (session_id and user_id):
            raise ValueError("Either session_id or user_id must be provided")

        # Retrieve CreditTransaction
        find_filter: CreditTransactionWhereInput = {
            "type": CreditTransactionType.TOP_UP,
            "isActive": False,
            "amount": {"gt": 0},
        }
        if session_id:
            find_filter["transactionKey"] = session_id
        if user_id:
            find_filter["userId"] = user_id

        # Find the most recent inactive top-up transaction
        credit_transaction = await CreditTransaction.prisma().find_first(
            where=find_filter,
            order={"createdAt": "desc"},
        )

        # This can be called multiple times for one id, so ignore if already fulfilled
        if not credit_transaction:
            return

        # If the transaction is not a checkout session, then skip the fulfillment
        if not credit_transaction.transactionKey.startswith("cs_"):
            return

        # Retrieve the Checkout Session from the API
        checkout_session = await stripe_call(
            stripe.checkout.Session.retrieve_async,
            credit_transaction.transactionKey,
            expand=["payment_intent"],
        )

        # Check the Checkout Session's payment_status property
        # to determine if fulfillment should be performed
        if checkout_session.payment_status in ["paid", "no_payment_required"]:
            if payment_intent := checkout_session.payment_intent:
                assert isinstance(payment_intent, stripe.PaymentIntent)
                new_transaction_key = payment_intent.id
            else:
                new_transaction_key = None

            activation = await self._enable_transaction(
                transaction_key=credit_transaction.transactionKey,
                new_transaction_key=new_transaction_key,
                user_id=credit_transaction.userId,
                metadata=SafeJson(checkout_session),
            )
            if activation is not None:
                _track_billing_event(
                    PostHogEvent.TOPUP_COMPLETED,
                    credit_transaction.userId,
                    {
                        "amount_credits": credit_transaction.amount,
                        "top_up_type": "CHECKOUT",
                        "amount_cents": checkout_session.amount_total,
                        "currency": checkout_session.currency,
                    },
                )

    async def get_credits(
        self, user_id: str, organization_id: str | None = None
    ) -> int:
        user_id = self._billing_user(user_id)
        balance, _ = await self._get_credits(user_id)
        return balance

    async def get_transaction_history(
        self,
        user_id: str,
        transaction_count_limit: int | None = 100,
        transaction_time_ceiling: datetime | None = None,
        transaction_type: str | None = None,
        cursor: str | None = None,
        viewer_organization_id: str | None = None,
        spend_view: SpendView | None = None,
    ) -> TransactionHistory:
        # A personal wallet is its owner's alone: no view applies to it, and no
        # one else reads it, whatever an organization's membership says or
        # however long ago the cached owner lookup ran.
        owner = self._billing_user(user_id)
        reader = spend_view.user_id if spend_view is not None else user_id
        if user_id != owner or reader != owner:
            raise NotAuthorizedError("Only its owner reads a personal wallet's history")
        return await get_credit_history(
            user_id=owner,
            transaction_count_limit=transaction_count_limit,
            transaction_time_ceiling=transaction_time_ceiling,
            transaction_type=transaction_type,
            cursor=cursor,
            viewer_organization_id=viewer_organization_id,
        )

    async def get_refund_requests(
        self, user_id: str, limit: int = MAX_CREDIT_REFUND_REQUESTS_FETCH
    ) -> list[RefundRequest]:
        user_id = self._billing_user(user_id)
        return [
            RefundRequest(
                id=r.id,
                user_id=r.userId,
                transaction_key=r.transactionKey,
                amount=r.amount,
                reason=r.reason,
                result=r.result,
                status=r.status,
                created_at=r.createdAt,
                updated_at=r.updatedAt,
            )
            for r in await CreditRefundRequest.prisma().find_many(
                where={"userId": user_id},
                order={"createdAt": "desc"},
                take=limit,
            )
        ]

    async def list_invoices(
        self, user_id: str, limit: int = 24
    ) -> list[InvoiceListItem]:
        user_id = self._billing_user(user_id)
        # Skip the Stripe call entirely for users that have never been
        # provisioned a customer — listing invoices must NOT have the side
        # effect of creating a Stripe Customer record (would orphan billable
        # customers for every beta user that opens the billing page).
        user = await get_user_by_id(user_id)
        if not user.stripe_customer_id:
            return []

        # Bound limit to Stripe's per-page maximum (100) and at least 1
        limit = max(1, min(limit, 100))

        try:
            invoices = await stripe_call(
                stripe.Invoice.list_async,
                customer=user.stripe_customer_id,
                limit=limit,
            )
        except stripe.StripeError:
            logger.exception("Stripe invoice list failed for user %s", user_id)
            return []

        return [
            InvoiceListItem(
                id=invoice.id or "",
                number=invoice.number,
                created_at=datetime.fromtimestamp(
                    invoice.created or 0, tz=timezone.utc
                ),
                total_cents=invoice.total or 0,
                amount_paid_cents=invoice.amount_paid or 0,
                currency=(invoice.currency or "usd").lower(),
                status=invoice.status or "open",
                description=invoice.description,
                hosted_invoice_url=invoice.hosted_invoice_url,
                invoice_pdf_url=invoice.invoice_pdf,
            )
            for invoice in invoices.data
        ]


def _refund_hold_key(payment_intent: str) -> str:
    """The credits of an auto-approved refund until Stripe names the refund."""
    return f"REFUND-HOLD-{payment_intent}"


async def _top_up_of_an_erased_account(
    transaction: CreditTransaction, request: stripe.Refund | stripe.Dispute
) -> bool:
    """The top-up's account was erased (SECRT-2854): its ledger stays for tax,
    but there is no User row left to credit, debit or name in evidence, so the
    refund or dispute is logged and left alone instead of failing every
    delivery. A dispute still needs answering in Stripe, by hand."""
    if await User.prisma().find_unique(where={"id": transaction.userId}):
        return False
    log = logger.error if isinstance(request, stripe.Dispute) else logger.warning
    log(
        f"Ignoring {request.id} (${request.amount / 100:.2f}): its top-up "
        f"{transaction.transactionKey} belongs to an erased account"
    )
    return True


async def _report_won_after_its_take(dispute: stripe.Dispute) -> None:
    """A dispute won after its credits were taken when it opened: the money
    stayed and nothing returns the credits, so a person must. ERROR reaches
    Sentry; a redelivery logs it again, which Sentry groups."""
    if dispute.status != "won":
        return
    taken = await CreditTransaction.prisma().find_first(
        where={"transactionKey": dispute.id, "type": CreditTransactionType.REFUND}
    )
    if taken:
        logger.error(
            f"Dispute {dispute.id} was won, but its credits were taken when it"
            " opened; return them by hand"
        )


def _top_up_credits_for_cents(top_up: CreditTransaction, cents: int) -> int:
    """Credits of a top-up that `cents` of its charge paid for, rounded up. The
    charge is the PaymentIntent stored on activation; without one, cents are credits."""
    metadata = top_up.metadata if isinstance(top_up.metadata, dict) else {}
    payment_intent = metadata.get("payment_intent")
    charged = payment_intent.get("amount") if isinstance(payment_intent, dict) else 0
    if not charged or charged == top_up.amount:
        return cents
    return -(-top_up.amount * cents // charged)


async def _top_up_credited_for_request(
    user_id: str, idempotency_key: str, amount: int
) -> bool:
    """Whether a top-up of *amount* for this request was already credited. An
    inactive one (declined, or still unconfirmed) doesn't count, so the request
    can retry. Looked for within the reconciliation's window: a row is dated when
    it is credited, so that misses only a repeat sent a month after its save was
    credited, and a page keeps its key only until its save succeeds."""
    rows = await query_raw_with_schema(
        """
        SELECT 1 FROM {schema_prefix}"CreditTransaction"
        WHERE "userId" = $1
          AND "type" = 'TOP_UP'
          AND "isActive" = true
          AND "metadata"->>'idempotency_key' = $2
          AND "amount" = $3
          AND "createdAt" > (now() AT TIME ZONE 'UTC') - $4 * INTERVAL '1 day'
        LIMIT 1
        """,
        user_id,
        idempotency_key,
        amount,
        WINDOW_DAYS,
    )
    return bool(rows)


async def _awaits_confirmation(user_id: str) -> bool:
    """`UserCredit.awaits_confirmation`. Only a request's top-up carries a key:
    a checkout waits for its customer as long as they like."""
    rows = await query_raw_with_schema(
        """
        SELECT 1 FROM {schema_prefix}"CreditTransaction"
        WHERE "userId" = $1
          AND "type" = 'TOP_UP'
          AND "isActive" = false
          AND "metadata"->>'idempotency_key' IS NOT NULL
          AND "metadata"->>($2::text) IS NULL
          AND "createdAt" > (now() AT TIME ZONE 'UTC') - $3 * INTERVAL '1 second'
        LIMIT 1
        """,
        user_id,
        NOT_CHARGED_METADATA,
        _UNCONFIRMED_SECONDS,
    )
    return bool(rows)


# How long a run's spend waits for a top-up already on its way.
_RUN_LOCK_WAIT_SECONDS = 10

# How long a charge nobody confirmed may still go through at Stripe.
_UNCONFIRMED_SECONDS = 120


def _one_request(
    idempotency_key: str | None, attempt_id: str, payment_method_id: str
) -> stripe.RequestOptions:
    """For a charge a person is waiting on: sent once, under a Stripe key of its
    own. The SDK would send it again by itself after a lost answer, and if that
    one were refused (too many requests, say), its refusal would hide that the
    first may have charged."""
    if idempotency_key is None:
        return {}
    return {
        "idempotency_key": f"top-up-{attempt_id}-{payment_method_id}",
        "max_network_retries": 0,
    }


def _is_under(auto_top_up: AutoTopUpConfig, balance: int) -> bool:
    """Whether *balance* calls for a top-up; never while it is switched off."""
    return bool(auto_top_up.threshold) and balance < auto_top_up.threshold


def _auto_top_up_key(user_id: str, metadata: UsageTransactionMetadata) -> str:
    """One auto top-up per graph execution or chat. A top-up stays inactive
    until its charge succeeds, so the key is what stops a repeat charge."""
    return f"AUTO-TOP-UP-{user_id}-{metadata.graph_exec_id or metadata.chat_session_id}"


async def _has_tried_to_top_up(
    user_id: str, metadata: UsageTransactionMetadata
) -> bool:
    """Whether the run or chat has had its automatic top-up, and it failed or
    is still pending: only such a one keeps its key, a charged one takes the
    payment's. Also under the key chats had before they had their own id."""
    keys = [_auto_top_up_key(user_id, metadata)]
    if chat_id := metadata.chat_session_id:
        keys.append(f"AUTO-TOP-UP-{user_id}-copilot-session-{chat_id}")
    tried = await CreditTransaction.prisma().find_first(
        where={"transactionKey": {"in": keys}, "userId": user_id}
    )
    return tried is not None


class DisabledUserCredit(UserCreditBase):
    async def get_credits(self, *args, **kwargs) -> int:
        return 100

    async def get_transaction_history(self, *args, **kwargs) -> TransactionHistory:
        return TransactionHistory(transactions=[], next_transaction_time=None)

    async def get_refund_requests(self, *args, **kwargs) -> list[RefundRequest]:
        return []

    async def spend_credits(self, *args, **kwargs) -> int:
        return 0

    async def top_up_credits(self, *args, **kwargs):
        pass

    async def grant_credits(self, *args, **kwargs) -> int:
        return 100

    async def onboarding_reward(self, *args, **kwargs) -> bool:
        return True

    async def top_up_intent(self, *args, **kwargs) -> str:
        return ""

    async def top_up_refund(self, *args, **kwargs) -> int:
        return 0

    async def deduct_credits(self, *args, **kwargs):
        pass

    async def handle_dispute(self, *args, **kwargs):
        pass

    async def fulfill_checkout(self, *args, **kwargs):
        pass


async def get_user_credit_model(user_id: str) -> UserCreditBase:
    """Return the credit model for a user.

    The ``user_id`` parameter is currently unused but retained for ABI
    stability — many callers already pass it, and the function may need to
    branch on user identity again in the future.
    """
    _ = user_id
    if not settings.config.enable_credit:
        return DisabledUserCredit()
    return UserCredit()


async def get_credit_model(
    user_id: str, organization_id: str | None = None
) -> UserCreditBase:
    """Return the appropriate credit model based on context.

    When a non-personal ``organization_id`` is supplied, billing operations
    are routed to the org-level credit tables via ``OrgCreditModel``.
    Personal orgs use the standard per-user model bound to the org owner's
    wallet. No-org requests use the caller's user wallet.
    """
    if not settings.config.enable_credit:
        return DisabledUserCredit()
    if organization_id:
        from backend.data.org_credit import OrgCreditModel, get_personal_org_owner

        # Personal orgs bill the owner's user wallet (single-ledger), so use
        # the full-featured user model — OrgCreditModel has no Stripe
        # top-up/refund/checkout, and ctx.org_id falls back to the personal
        # org for every ordinary request.
        # TODO(org-billing): route personal orgs through OrgCreditModel once
        # org-level Stripe (top_up_intent/fulfill_checkout/top_up_refund)
        # rolls out.
        personal_owner_id = await get_personal_org_owner(organization_id)
        if personal_owner_id is None:
            return OrgCreditModel(organization_id)
        return UserCredit(billing_user_id=personal_owner_id)
    return UserCredit()


def get_block_costs() -> dict[str, list["BlockCost"]]:
    return {block().id: costs for block, costs in BLOCK_COSTS.items()}


def get_block_cost(block: "Block") -> list["BlockCost"]:
    return BLOCK_COSTS.get(block.__class__, [])


async def get_stripe_customer_id(user_id: str) -> str:
    user = await get_user_by_id(user_id)

    if user.stripe_customer_id:
        return user.stripe_customer_id

    # Race protection: two concurrent calls (e.g. user double-clicks "Upgrade",
    # or any retried request) would each pass the check above and create their
    # own Stripe Customer, leaving an orphaned billable customer in Stripe.
    # Pass an idempotency_key so Stripe collapses concurrent + retried calls
    # into the same Customer object server-side. The 24h Stripe idempotency
    # window comfortably covers any realistic in-flight retry scenario.
    customer = await stripe_call(
        stripe.Customer.create_async,
        name=user.name or "",
        email=user.email,
        metadata={"user_id": user_id},
        idempotency_key=f"customer-create-{user_id}",
    )
    await User.prisma().update(
        where={"id": user_id}, data={"stripeCustomerId": customer.id}
    )
    get_user_by_id.cache_delete(user_id)
    return customer.id


async def set_auto_top_up(user_id: str, config: AutoTopUpConfig):
    await User.prisma().update(
        where={"id": user_id},
        data={"topUpConfig": SafeJson(config.model_dump())},
    )
    get_user_by_id.cache_delete(user_id)


async def set_subscription_tier(
    user_id: str, tier: SubscriptionTier, *, track_lifecycle: bool = True
) -> None:
    """Set the user's subscription tier, then sync the PostHog person in the
    background, since it carries the tier. ``track_lifecycle=False`` is for
    ``sync_subscription_from_stripe``, which decides that itself, and for the
    periodic tier sweep, whose users the daily lifecycle sweep covers.

    A drop from a plan or trial to NO_TIER stamps ``subscriptionEndedAt``, which
    keeps product mail going for the win-back window; any other tier clears it."""
    data: UserUpdateInput = {
        "subscriptionTier": tier,
    }
    if tier == SubscriptionTier.NO_TIER:
        # One conditional write, so the tier and the stamp change together and
        # a repeated NO_TIER write doesn't restart the window.
        await User.prisma().update_many(
            where={
                "id": user_id,
                "subscriptionTier": {"not": SubscriptionTier.NO_TIER},
            },
            data={**data, "subscriptionEndedAt": datetime.now(timezone.utc)},
        )
    else:
        data["subscriptionEndedAt"] = None
        await User.prisma().update(where={"id": user_id}, data=data)
    invalidate_subscription_caches(user_id)
    if track_lifecycle:
        schedule_posthog_lifecycle_sync(user_id)


async def invalidate_billing_lookups(customer_id: str) -> None:
    """Drop the customer's cached billing lookups on every worker: the active
    subscription and any pending change. Every path that changes the
    customer's subscription in Stripe calls this after the change; it never
    raises. Both at once, so a Redis outage costs the caller one deadline,
    not two in a row."""
    await asyncio.gather(
        invalidate_active_subscription_cache(customer_id),
        invalidate_pending_subscription_change(customer_id),
    )


def invalidate_subscription_caches(user_id: str) -> None:
    get_user_by_id.cache_delete(user_id)
    # Also invalidate the rate-limit tier cache so CoPilot picks up the new
    # tier immediately rather than waiting up to 5 minutes for the TTL to expire.
    from backend.copilot.rate_limit import get_user_tier  # local import avoids circular

    get_user_tier.cache_delete(user_id)  # type: ignore[attr-defined]
    # The billing lookups need nothing here: they are read from the Stripe
    # subscription alone, and every path that changes it in Stripe
    # (including the payment-failure cancel) calls invalidate_billing_lookups.


# Set as ``cancellation_details.comment`` when a failed renewal finds that the
# customer replaced that subscription with another plan. The deletion webhook
# reads it so that cancel is not reported as the customer leaving.
REPLACED_PLAN_CANCELLATION_COMMENT = "autogpt:replaced_by_another_plan"
# On a trial without a chargeable card, ended so Checkout can sell the plan the
# person just chose. Its deletion webhook still takes them out of the trial
# group but sends no "trial ended" notice: they are paying for a plan.
TRIAL_ENDED_FOR_CHECKOUT_CANCELLATION_COMMENT = "autogpt:trial_ended_for_checkout"
# On the immediate cancel made when the user deletes their account. The webhooks
# it sets off still sync the tier, but skip the ended emails, the MailerLite
# moves and the person-level analytics: the account sends its own confirmation
# and its PostHog person is erased.
ACCOUNT_DELETION_CANCELLATION_COMMENT = "autogpt:account_deleted"

# Every status Stripe can still cancel. ``incomplete_expired`` and ``canceled``
# are terminal: Stripe refuses to cancel them, so they are never listed.
CancellableSubscriptionStatus = Literal[
    "active", "trialing", "past_due", "unpaid", "paused", "incomplete"
]
# A deleted account ends all of them, unpaid ones included: cancelling stops
# Stripe collecting their open invoices, so what is still owed is written off.
_ACCOUNT_DELETION_STATUSES: tuple[CancellableSubscriptionStatus, ...] = get_args(
    CancellableSubscriptionStatus
)


def is_account_deletion_cancellation(subscription: dict) -> bool:
    """Whether this subscription was ended because its account was deleted."""
    details = subscription.get("cancellation_details") or {}
    return details.get("comment") == ACCOUNT_DELETION_CANCELLATION_COMMENT


async def cancel_all_subscriptions_now(user_id: str) -> int:
    """End every subscription Stripe can still cancel now, for a deleted account:
    trials, paid plans, and past-due, unpaid, paused or incomplete ones.

    No invoice, no proration and no refund; Stripe stops collecting the open
    invoices of what it cancels. The customer's open Checkouts expire first, so
    one finished later in another tab can't subscribe or charge the closed
    account, and one that completes meanwhile is listed and cancelled below.
    Returns how many subscriptions were cancelled: 0 for a user without a
    Stripe customer, which this never creates. Raises stripe.StripeError so
    the caller can stop before closing the account.
    """
    # Read past the five-minute user cache, so a customer saved since it was
    # filled can't be missed and its plan left running.
    get_user_by_id.cache_delete(user_id)
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return 0
    await expire_all_open_checkouts(user.stripe_customer_id)
    return await _cancel_customer_subscriptions(
        user.stripe_customer_id,
        at_period_end=False,
        cancellation_comment=ACCOUNT_DELETION_CANCELLATION_COMMENT,
        statuses=_ACCOUNT_DELETION_STATUSES,
    )


async def _cancel_customer_subscriptions(
    customer_id: str,
    exclude_sub_id: str | None = None,
    at_period_end: bool = False,
    cancellation_comment: str | None = None,
    statuses: tuple[CancellableSubscriptionStatus, ...] = ("active", "trialing"),
) -> int:
    """Cancel all billable Stripe subscriptions for a customer, optionally excluding one.

    Cancels both ``active`` and ``trialing`` subscriptions, since trialing subs will
    start billing once the trial ends and must be cleaned up on downgrade/upgrade to
    avoid double-charging or charging users who intended to cancel.

    When ``at_period_end=True``, paid subscriptions retain access through their
    paid period. Trials always end immediately without invoicing or proration.

    Uses the async Stripe client. Raises stripe.StripeError on list/cancel failure so callers
    that need strict consistency can react; cleanup callers can catch and log instead.

    ``cancellation_comment`` is set as ``cancellation_details.comment`` on an
    immediate cancel, where the subscription's deletion webhook can read it.

    ``statuses`` are the ones listed and cancelled; widen them only for an
    immediate cancel. Every status but ``trialing`` takes the paid road.

    Returns the number of subscriptions cancelled/scheduled for cancellation.
    """
    # Query each status separately; Stripe's list API accepts a single status
    # filter at a time (no OR), and by default we skip canceled/incomplete/
    # past_due subs rather than filter them out client-side via status="all".
    seen_ids: set[str] = set()
    try:
        await _cancel_listed_subscriptions(
            customer_id,
            seen_ids,
            exclude_sub_id,
            at_period_end,
            cancellation_comment,
            statuses,
        )
    finally:
        if seen_ids:
            await invalidate_billing_lookups(customer_id)
    return len(seen_ids)


async def _cancel_listed_subscriptions(
    customer_id: str,
    seen_ids: set[str],
    exclude_sub_id: str | None,
    at_period_end: bool,
    cancellation_comment: str | None,
    statuses: tuple[CancellableSubscriptionStatus, ...],
) -> None:
    for status in statuses:
        subscriptions = await stripe_call(
            stripe.Subscription.list_async,
            customer=customer_id,
            status=status,
            limit=10,
        )
        async for sub in stripe_list_items(subscriptions):
            sub_id = sub["id"]
            if exclude_sub_id and sub_id == exclude_sub_id:
                continue
            if sub_id in seen_ids:
                continue
            seen_ids.add(sub_id)
            if at_period_end and status != "trialing":
                # Stripe rejects modify(cancel_at_period_end=True) with 400 when a
                # Subscription Schedule is attached (e.g. the user previously
                # queued a paid→paid downgrade and is now clicking "Cancel").
                # Release the schedule first so the cancel flag can be set; the
                # schedule's pending phase change is superseded by the cancel.
                existing_schedule = sub.schedule
                if existing_schedule:
                    schedule_id = (
                        existing_schedule
                        if isinstance(existing_schedule, str)
                        else existing_schedule.id
                    )
                    await _release_schedule_ignoring_terminal(
                        schedule_id, "_cancel_customer_subscriptions"
                    )
                await stripe_call(
                    stripe.Subscription.modify_async, sub_id, cancel_at_period_end=True
                )
            elif status == "trialing":
                canceled = await stripe_call(
                    stripe.Subscription.cancel_async,
                    sub_id,
                    **_cancel_params(cancellation_comment, trial=True),
                )
                if (stripe_dict(sub).get("metadata") or {}).get("trial_enrollment_id"):
                    await sync_subscription_from_stripe(stripe_dict(canceled))
            else:
                await stripe_call(
                    stripe.Subscription.cancel_async,
                    sub_id,
                    **_cancel_params(cancellation_comment, trial=False),
                )


def _cancel_params(
    cancellation_comment: str | None, *, trial: bool
) -> stripe.params.SubscriptionCancelParams:
    """A trial ends without an invoice or proration; a comment, when given,
    becomes ``cancellation_details.comment``."""
    params: stripe.params.SubscriptionCancelParams = {}
    if trial:
        params["invoice_now"] = False
        params["prorate"] = False
    if cancellation_comment:
        params["cancellation_details"] = {"comment": cancellation_comment}
    return params


async def cancel_stripe_subscription(user_id: str) -> bool:
    """Cancel trials immediately and paid subscriptions at period end.

    A paid subscription stays active until the end of the billing period so the user
    keeps their tier for the time they already paid for. The ``customer.subscription.deleted``
    webhook fires at period end and downgrades the DB tier to BASIC.

    Returns True if at least one subscription was found and scheduled for cancellation,
    False if the customer had no active/trialing subscriptions (e.g., admin-granted tier
    with no associated Stripe subscription). When False, the caller should update the
    DB tier directly since no webhook will fire to do it.

    Raises stripe.StripeError if any modification fails, so the caller can avoid
    updating the DB tier when Stripe is inconsistent.
    """
    # Guard: only proceed if the user already has a Stripe customer ID.  Calling
    # get_stripe_customer_id for a user who has never had a paid subscription would
    # create an orphaned, potentially-billable Stripe Customer object — we avoid that
    # by returning False early so the caller can downgrade the DB tier directly.
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return False

    customer_id = user.stripe_customer_id
    try:
        cancelled_count = await _cancel_customer_subscriptions(
            customer_id, at_period_end=True
        )
        if cancelled_count > 0:
            current_tier = user.subscription_tier or SubscriptionTier.NO_TIER
            _track_billing_event(
                PostHogEvent.SUBSCRIPTION_CANCELLATION_SCHEDULED,
                user_id,
                {"subscription_tier": current_tier.value},
            )
        return cancelled_count > 0
    except stripe.StripeError:
        logger.warning(
            "cancel_stripe_subscription: Stripe error while cancelling subs for user %s",
            user_id,
        )
        raise


async def get_proration_credit_cents(user_id: str, monthly_cost_cents: int) -> int:
    """Return the prorated credit (in cents) the user would receive if they upgraded now.

    Fetches the user's active Stripe subscription to determine how many seconds
    remain in the current billing period, then calculates the unused portion of
    the monthly cost. Returns 0 for BASIC/ENTERPRISE users or when no active sub
    is found.
    """
    if monthly_cost_cents <= 0:
        return 0
    # Guard: only query Stripe if the user already has a customer ID.  Admin-granted
    # paid tiers have no Stripe record; calling get_stripe_customer_id would create an
    # orphaned customer on every billing-page load for those users.
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return 0
    try:
        sub = await _get_active_subscription_cached(user.stripe_customer_id)
        # Proration only applies to a paid, active subscription — a trialing
        # sub has no paid time to prorate. Matches the previous active-only
        # query (status="active") while sharing the cached lookup.
        if sub is None or sub.status != "active":
            return 0
        period_start = sub.current_period_start
        period_end = sub.current_period_end
        if period_start is None or period_end is None:
            return 0
        now = int(time.time())
        total_seconds = period_end - period_start
        remaining_seconds = max(period_end - now, 0)
        if total_seconds <= 0:
            return 0
        return int(monthly_cost_cents * remaining_seconds / total_seconds)
    except Exception:
        logger.warning(
            "get_proration_credit_cents: failed to compute proration for user %s",
            user_id,
        )
        return 0


# Ordered from least- to most-privileged. Used to distinguish upgrades
# (move right) from downgrades (move left); ENTERPRISE is admin-managed and
# never reached via self-service flows.
_TIER_ORDER: tuple[SubscriptionTier, ...] = (
    SubscriptionTier.NO_TIER,
    SubscriptionTier.TRIAL,
    SubscriptionTier.BASIC,
    SubscriptionTier.PRO,
    SubscriptionTier.MAX,
    SubscriptionTier.BUSINESS,
    SubscriptionTier.ENTERPRISE,
)


def _tier_rank(tier: SubscriptionTier) -> int:
    return _TIER_ORDER.index(tier)


def is_tier_upgrade(current: SubscriptionTier, target: SubscriptionTier) -> bool:
    return _tier_rank(target) > _tier_rank(current)


def is_tier_downgrade(current: SubscriptionTier, target: SubscriptionTier) -> bool:
    return _tier_rank(target) < _tier_rank(current)


class NothingCharged(Exception):
    """A request's top-up ended before any card was charged, for certain, and
    not by a card's own answer."""


class CardDeclinedError(Exception):
    """Every saved card was declined, or the first one on an automatic top-up.
    The message is Stripe's own reason, which is written for the cardholder and
    carries no request id."""

    def __init__(self, message: str, needs_authentication: bool = False):
        super().__init__(message)
        self.needs_authentication = needs_authentication


class PendingChangeUnknown(Exception):
    """Raised when pending-change state cannot be determined (e.g. PostHog
    price-id lookup failed). Propagates past the pending-change cache so the next
    request retries instead of serving a stale `None` for the TTL window."""


async def _get_active_subscription(customer_id: str) -> stripe.Subscription | None:
    """Return the customer's active or trialing subscription, or None."""
    for status in ("active", "trialing"):
        subs = await stripe_call(
            stripe.Subscription.list_async, customer=customer_id, status=status, limit=1
        )
        if subs.data:
            return subs.data[0]
    return None


async def _get_active_subscription_cached(
    customer_id: str,
) -> ActiveSubscription | None:
    """Short-TTL per-customer cache over :func:`_get_active_subscription`.

    ``get_subscription_status`` resolves the active subscription up to three
    times in a single request (billing cycle, period end, proration), and the
    endpoint is hit on essentially every authenticated page load (PaywallGate
    wraps the app shell). Without a cache each of those repeats a Stripe
    ``Subscription.list`` — the same customer's live sub fetched several times
    per request, and again on every page view. A brief cache collapses them
    into one lookup per customer per window.

    The cache lives in Redis and is versioned per customer, so a subscription
    change (``invalidate_active_subscription_cache``) is seen by every API
    worker on its next read rather than only by the one that made it. Redis
    trouble falls through to Stripe within a short deadline (see
    ``backend.data.subscription_lookup_cache``). Subscription mutation flows
    keep calling :func:`_get_active_subscription` directly so they always act
    on fresh Stripe state.
    """
    return await read_active_subscription(
        customer_id, lambda: _get_active_subscription(customer_id)
    )


async def get_user_billing_cycle(user_id: str) -> BillingCycle | None:
    """Return the billing cycle ("monthly"/"yearly") of the user's active sub.

    Resolves cycle by matching the active subscription's price ID against the
    PostHog-configured monthly/yearly price IDs for the user's current
    tier, falling back to scanning every priceable tier (handles the brief
    window during a tier change where DB tier and Stripe price disagree).
    Returns None when there's no Stripe customer, no active sub, or the price
    ID doesn't match any configured cycle (e.g. legacy unconfigured price).
    """
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return None
    try:
        sub = await _get_active_subscription_cached(user.stripe_customer_id)
    except stripe.StripeError:
        logger.warning(
            "get_user_billing_cycle: Stripe lookup failed for user %s", user_id
        )
        return None
    if sub is None or not sub.price_id:
        return None
    current_price_id = sub.price_id

    priceable = (
        SubscriptionTier.BASIC,
        SubscriptionTier.PRO,
        SubscriptionTier.MAX,
        SubscriptionTier.BUSINESS,
    )
    monthly_prices, yearly_prices = await asyncio.gather(
        asyncio.gather(*[get_subscription_price_id(t, "monthly") for t in priceable]),
        asyncio.gather(*[get_subscription_price_id(t, "yearly") for t in priceable]),
    )
    price_to_cycle: dict[str, BillingCycle] = {}
    for pid in monthly_prices:
        if pid:
            price_to_cycle[pid] = "monthly"
    for pid in yearly_prices:
        if pid:
            price_to_cycle[pid] = "yearly"
    return price_to_cycle.get(current_price_id)


async def get_active_subscription_period_end(user_id: str) -> int | None:
    """Return the Unix timestamp of the active sub's current_period_end, or None.

    Used to surface "next invoice on {date}" in upgrade dialog UX. Returns None
    for users without a Stripe customer or active sub. Stripe failures swallow
    to None — UX falls back to generic copy if the lookup misfires.
    """
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return None
    try:
        sub = await _get_active_subscription_cached(user.stripe_customer_id)
    except stripe.StripeError:
        logger.warning(
            "get_active_subscription_period_end: Stripe lookup failed for user %s",
            user_id,
        )
        return None
    if sub is None:
        return None
    return sub.current_period_end or None


# Substrings Stripe uses in InvalidRequestError messages when the schedule is
# already in a terminal state (released / completed / canceled) and therefore
# cannot be released again. We only swallow the error when one of these appears;
# anything else (typo'd schedule id, wrong subscription, 404, etc.) must
# propagate so bugs aren't masked as silent no-ops.
_TERMINAL_SCHEDULE_ERROR_SUBSTRINGS = (
    "already been released",
    "already released",
    "already been completed",
    "already completed",
    "already been canceled",
    "already been cancelled",
    "already canceled",
    "already cancelled",
    "is not active",
    "is not in a state",
)


async def _release_schedule_ignoring_terminal(
    schedule_id: str, log_context: str
) -> bool:
    """Release a Stripe schedule; swallow InvalidRequestError on terminal state.

    Returns True if the release call succeeded, False if the schedule was
    already in a terminal (released / completed / canceled) state. Any other
    Stripe error — including non-terminal InvalidRequestErrors such as typo'd
    ids or 404s — propagates so the caller can surface the failure instead of
    silently masking a bug.
    """
    try:
        await stripe_call(stripe.SubscriptionSchedule.release_async, schedule_id)
        return True
    except stripe.InvalidRequestError as e:
        message = getattr(e, "user_message", None) or str(e)
        if not any(
            marker in message.lower() for marker in _TERMINAL_SCHEDULE_ERROR_SUBSTRINGS
        ):
            logger.warning(
                "%s: schedule %s release failed with non-terminal"
                " InvalidRequestError (%s); re-raising",
                log_context,
                schedule_id,
                message,
            )
            raise
        logger.warning(
            "%s: schedule %s not releasable (%s); treating as already released",
            log_context,
            schedule_id,
            message,
        )
        return False


async def _schedule_downgrade_at_period_end(
    sub: stripe.Subscription,
    new_price_id: str,
    user_id: str,
    tier: SubscriptionTier,
) -> None:
    """Create a Subscription Schedule that defers a tier change to period end.

    Stripe's Subscription Schedule drives an existing subscription through a
    series of phases. By keeping the current price for the remainder of the
    billing period and switching to ``new_price_id`` afterwards, the user does
    NOT receive an immediate proration charge and keeps their current tier
    until period end.

    Stripe allows at most one active schedule per subscription and rejects
    ``SubscriptionSchedule.create`` if either (a) a schedule is already
    attached to the subscription or (b) ``cancel_at_period_end=True`` is set.
    Both conditions mean the user is overwriting a pending change they made
    earlier (e.g. BUSINESS→BASIC cancel, now switching to BUSINESS→PRO
    downgrade). We clear the conflicting state first so the new schedule can
    be created. These defensive reads serialize through Stripe's own atomic
    operations — by the time modify/release returns, the subscription is in a
    known-clean state for the subsequent create.
    """
    sub_id = sub.id
    items = sub.items.data
    if not items:
        raise ValueError(f"Subscription {sub_id} has no items; cannot schedule")
    price = items[0].price
    current_price_id = price if isinstance(price, str) else price.id
    period_start = items[0].current_period_start
    period_end = items[0].current_period_end

    if sub.cancel_at_period_end:
        await stripe_call(
            stripe.Subscription.modify_async, sub_id, cancel_at_period_end=False
        )
        logger.info(
            "_schedule_downgrade_at_period_end: cleared cancel_at_period_end"
            " on sub %s for user %s before scheduling downgrade",
            sub_id,
            user_id,
        )
    if sub.schedule:
        existing_schedule_id = (
            sub.schedule if isinstance(sub.schedule, str) else sub.schedule.id
        )
        await _release_schedule_ignoring_terminal(
            existing_schedule_id, "_schedule_downgrade_at_period_end"
        )

    # Create + modify as a two-step transaction. If modify fails (network,
    # Stripe 500) the created schedule is orphaned AND attached to the
    # subscription, which blocks any future Stripe-side change until manually
    # released. Roll back by releasing the orphan, then re-raise so the caller
    # sees the original failure.
    schedule = await stripe_call(
        stripe.SubscriptionSchedule.create_async, from_subscription=sub_id
    )
    try:
        await stripe_call(
            stripe.SubscriptionSchedule.modify_async,
            schedule.id,
            phases=[
                {
                    "items": [{"price": current_price_id, "quantity": 1}],
                    "start_date": period_start,
                    "end_date": period_end,
                    "proration_behavior": "none",
                },
                {
                    "items": [{"price": new_price_id, "quantity": 1}],
                    "proration_behavior": "none",
                },
            ],
            metadata={"user_id": user_id, "pending_tier": tier.value},
        )
    except stripe.StripeError:
        logger.exception(
            "_schedule_downgrade_at_period_end: modify failed for schedule %s"
            " on sub %s user %s; attempting rollback release",
            schedule.id,
            sub_id,
            user_id,
        )
        try:
            await _release_schedule_ignoring_terminal(
                schedule.id, "_schedule_downgrade_at_period_end_rollback"
            )
        except stripe.StripeError:
            logger.exception(
                "_schedule_downgrade_at_period_end: rollback release also failed"
                " for orphaned schedule %s on sub %s user %s; manual cleanup"
                " required",
                schedule.id,
                sub_id,
                user_id,
            )
        raise
    logger.info(
        "modify_stripe_subscription_for_tier: scheduled sub %s downgrade for user %s → %s at %d",
        sub_id,
        user_id,
        tier,
        period_end,
    )


async def modify_stripe_subscription_for_tier(
    user_id: str,
    tier: SubscriptionTier,
    billing_cycle: BillingCycle = "monthly",
    *,
    proration_date: int | None = None,
    upgrade_preview: StoredUpgradePreview | None = None,
) -> bool:
    """Change a Stripe subscription to a new paid tier.

    Upgrades (e.g. PRO→BUSINESS) apply immediately via ``stripe.Subscription.modify``
    with ``proration_behavior="always_invoice"``: Stripe credits unused time on
    the old plan and charges the pro-rated amount for the new plan in the same
    billing cycle.

    Downgrades (e.g. BUSINESS→PRO) are deferred to the end of the current billing
    period via a Stripe Subscription Schedule: the user keeps their current tier
    for the time they already paid for, and the new tier takes effect when the
    next invoice is generated. The DB tier flip happens via the webhook fired
    when the schedule advances to its next phase.

    Returns:
        True  — a subscription was found and modified/scheduled successfully.
        False — no active/trialing subscription exists (e.g. admin-granted tier or
                first-time paid signup); caller should fall back to Checkout.

    Raises stripe.StripeError on API failures so callers can propagate a 502.
    Raises ValueError when no Stripe price ID is configured for the tier.
    """
    price_id = await get_subscription_price_id(tier, billing_cycle)
    if not price_id:
        raise ValueError(f"No Stripe price ID configured for tier {tier}")

    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return False
    current_tier = user.subscription_tier or SubscriptionTier.NO_TIER

    sub = await _get_active_subscription(user.stripe_customer_id)
    if sub is None:
        return False
    fields = stripe_dict(sub)
    if (fields.get("metadata") or {}).get("trial_enrollment_id"):
        if fields.get("status") == "trialing":
            raise ValueError("Manage your accepted trial plan in billing")
        await ensure_no_unconverted_trial(user_id, user.stripe_customer_id)
    items = sub.items.data
    if not items:
        return False
    sub_id = sub.id
    if upgrade_preview and (
        upgrade_preview.user_id != user_id
        or upgrade_preview.subscription_id != sub_id
        or upgrade_preview.target_price_id != price_id
        or upgrade_preview.item_id != items[0].id
        or upgrade_preview.current_price_id != items[0].price.id
        or upgrade_preview.quantity != items[0].quantity
        or upgrade_preview.preview.proration_date != proration_date
    ):
        raise UpgradePreviewUnavailable(
            "Your subscription changed. Review the upgrade again."
        )

    # Invalidate the cache unconditionally on exit (success OR failure): any
    # Stripe mutation below — clearing cancel_at_period_end, releasing an old
    # schedule, creating a new one — may have landed partially before an error
    # was raised, and the cached pending-change state would otherwise go stale
    # for up to 30s until the TTL expires.
    try:
        if is_tier_downgrade(current_tier, tier):
            await _schedule_downgrade_at_period_end(sub, price_id, user_id, tier)
            return True

        # Same-tier yearly→monthly is a cycle *downgrade*: the user is moving
        # from a longer commitment to a shorter one. Route it through the
        # period-end schedule so the dialog promise ("no charge today, switch
        # at end of yearly period") actually holds. Same-tier monthly→yearly
        # stays on the immediate proration path below — the user is committing
        # to more time, immediate billing is the correct semantic.
        if current_tier == tier:
            current_price = items[0].price
            current_price_id = (
                current_price if isinstance(current_price, str) else current_price.id
            )
            current_cycle = await _resolve_cycle_for_price_id(current_price_id)
            if current_cycle == "yearly" and billing_cycle == "monthly":
                await _schedule_downgrade_at_period_end(sub, price_id, user_id, tier)
                return True

        # Upgrade path. If a schedule is attached from a previous pending
        # downgrade, release it first — an upgrade expresses the user's
        # intent to be on this tier immediately, which overrides any pending
        # deferred change. Ignore terminal-state errors from release.
        if sub.schedule:
            existing_schedule_id = (
                sub.schedule if isinstance(sub.schedule, str) else sub.schedule.id
            )
            await _release_schedule_ignoring_terminal(
                existing_schedule_id, "modify_stripe_subscription_for_tier"
            )

        # If a paid→BASIC cancel is pending (cancel_at_period_end=True), clear it
        # as part of the upgrade — the user is explicitly choosing to stay on a
        # paid tier. Without this, the sub would be upgraded AND still cancelled
        # at period end, leaving a confusing dual state.
        # always_invoice + error_if_incomplete bill the prorated upgrade now and
        # roll the modify back if the auto-charge fails (instead of deferring).
        # Refresh metadata so the live sub reflects the new tier+cycle — the
        # backend derives tier from price_id, but Stripe-side dashboards and
        # downstream tooling read sub.metadata directly and otherwise see the
        # stale tier/cycle from the original checkout.
        modify_kwargs: dict = {
            "items": [{"id": items[0].id, "price": price_id}],
            "proration_behavior": "always_invoice",
            "payment_behavior": "error_if_incomplete",
            "metadata": {
                "user_id": user_id,
                "tier": tier.value,
                "billing_cycle": billing_cycle,
            },
        }
        if proration_date is not None:
            modify_kwargs["proration_date"] = proration_date
        if upgrade_preview is not None:
            modify_kwargs["items"][0]["quantity"] = upgrade_preview.quantity
            modify_kwargs["idempotency_key"] = (
                f"subscription-upgrade:{upgrade_preview.preview.preview_id}"
            )
        if sub.cancel_at_period_end:
            modify_kwargs["cancel_at_period_end"] = False

        # Retire definitive failures cached by Stripe. Connection errors and
        # 5xx may have charged, so they must retain the same idempotency key.
        try:
            await stripe_call(stripe.Subscription.modify_async, sub_id, **modify_kwargs)
        except stripe.CardError:
            if upgrade_preview is not None:
                await discard_subscription_upgrade_preview(
                    user_id, upgrade_preview.preview.preview_id
                )
            raise
        except stripe.InvalidRequestError as exc:
            if upgrade_preview is not None and exc.http_status in {400, 402}:
                await discard_subscription_upgrade_preview(
                    user_id, upgrade_preview.preview.preview_id
                )
            raise
        # Flip the DB tier immediately. The customer.subscription.updated webhook
        # will also fire and set it again — idempotent. Without this synchronous
        # update, the UI refetches before the webhook lands and shows the old
        # tier, making the upgrade look like a no-op to the user.
        #
        # Swallow DB-write exceptions here: Stripe is authoritative and the
        # modify above already succeeded (the user has been charged). If the
        # DB write fails and we re-raised, the API would return 5xx and the UI
        # would surface a failed upgrade to a user who was already charged.
        # The customer.subscription.updated webhook will reconcile the DB shortly.
        #
        # Only catch actual DB/connection failures — letting KeyError,
        # AttributeError etc. propagate so programming errors surface in Sentry
        # instead of being silently masked as benign DB-write-swallow events.
        db_flip_succeeded = False
        try:
            await set_subscription_tier(user_id, tier)
            db_flip_succeeded = True
        except (PrismaError, ConnectionError, asyncio.TimeoutError):
            logger.exception(
                "modify_stripe_subscription_for_tier: Stripe modify on sub %s"
                " succeeded for user %s → %s but DB tier flip failed; webhook"
                " will reconcile",
                sub_id,
                user_id,
                tier,
            )
        logger.info(
            "modify_stripe_subscription_for_tier: upgraded sub %s for user %s → %s",
            sub_id,
            user_id,
            tier,
        )
        # Only emit on real tier upgrade AND when the DB flip succeeded — the
        # ``customer.subscription.updated`` webhook is the fallback emit when
        # the DB flip fails, so gating here avoids double-firing on success.
        if db_flip_succeeded and is_tier_upgrade(current_tier, tier):
            _track_billing_event(
                PostHogEvent.SUBSCRIPTION_CHANGED,
                user_id,
                {
                    "change_type": "upgrade",
                    "previous_subscription_tier": current_tier.value,
                    "subscription_tier": tier.value,
                    "billing_cycle": billing_cycle,
                },
            )
        return True
    finally:
        await invalidate_billing_lookups(user.stripe_customer_id)


async def release_pending_subscription_schedule(user_id: str) -> bool:
    """Cancel any pending subscription change (scheduled downgrade or cancellation).

    Two pending-change mechanisms can be attached to a Stripe subscription:

    - **Subscription Schedule** (paid→paid downgrade): ``stripe.SubscriptionSchedule.release``
      detaches the schedule and lets the subscription continue on its current
      phase's price.
    - **cancel_at_period_end=True** (paid→BASIC cancel): clearing that flag via
      ``stripe.Subscription.modify`` keeps the subscription active indefinitely.

    Returns True if a pending change was found and reverted, False otherwise.
    """
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return False

    sub = await _get_active_subscription(user.stripe_customer_id)
    if sub is None:
        return False

    sub_id = sub.id
    did_anything = False
    schedule_released = False
    schedule_id: str | None = None
    try:
        if sub.schedule:
            schedule_id = (
                sub.schedule if isinstance(sub.schedule, str) else sub.schedule.id
            )
            schedule_released = await _release_schedule_ignoring_terminal(
                schedule_id, "release_pending_subscription_schedule"
            )
            if schedule_released:
                logger.info(
                    "release_pending_subscription_schedule: released schedule %s for user %s",
                    schedule_id,
                    user_id,
                )
                did_anything = True
        if sub.cancel_at_period_end:
            try:
                await stripe_call(
                    stripe.Subscription.modify_async, sub_id, cancel_at_period_end=False
                )
            except stripe.StripeError:
                if schedule_released:
                    logger.exception(
                        "release_pending_subscription_schedule: partial release"
                        " — schedule %s released but cancel_at_period_end clear"
                        " failed on sub %s for user %s; manual reconciliation"
                        " may be needed",
                        schedule_id,
                        sub_id,
                        user_id,
                    )
                raise
            did_anything = True
            logger.info(
                "release_pending_subscription_schedule: cleared cancel_at_period_end"
                " on sub %s for user %s",
                sub_id,
                user_id,
            )
    finally:
        if did_anything:
            await invalidate_billing_lookups(user.stripe_customer_id)
    return did_anything


async def get_pending_subscription_change(
    user_id: str,
) -> tuple[SubscriptionTier, datetime, BillingCycle | None] | None:
    """Return ``(pending_tier, effective_at, pending_cycle)`` when a change is queued, else ``None``.

    Reflects both Subscription Schedule phase transitions (paid→paid downgrade)
    and ``cancel_at_period_end=True`` (paid→BASIC cancel).

    Cached for 30 seconds per Stripe customer, for every API worker
    (``PENDING_CHANGES``, a versioned cache). *Why the cache exists:* this function
    runs on every dashboard/home fetch and would otherwise fire
    2× Subscription.list + 1× Schedule.retrieve per page load. A busy user
    polling the billing page would quickly brush up against Stripe's per-API
    rate limits; the 30s TTL absorbs dashboard polling while being short
    enough that the UI reconciles quickly after a downgrade / cancel action.

    *Invalidation contract.* The answer is read from the customer's Stripe
    subscription alone (``cancel_at_period_end`` and its schedule), never from
    the DB tier. Every call-site that changes those in Stripe MUST await
    ``invalidate_billing_lookups(customer_id)`` after the change,
    so the UI never shows a stale pending badge after a user-visible action;
    a read already in flight then can't store its old answer. Current
    invalidators (keep this list in sync when adding new mutators), each
    through ``invalidate_billing_lookups``, which drops the active-subscription
    lookup too:

    - ``sync_subscription_from_stripe`` — ``finally`` block: every
      subscription and schedule webhook, Stripe-side changes (billing portal,
      dashboard) and trial transitions, whether or not the tier changed.
    - ``_cancel_customer_subscriptions`` — ``finally`` block: user cancels,
      stale-subscription cleanup, and the payment-failure cancel.
    - ``modify_stripe_subscription_for_tier`` — ``finally`` block (covers
      upgrade path clear + downgrade-schedule create + any partial failure).
    - ``release_pending_subscription_schedule`` — ``finally`` block when a
      schedule release OR ``cancel_at_period_end`` clear succeeded.
    - ``handle_subscription_payment_failure`` — after paying a past-due
      invoice from the balance; ``handle_subscription_payment_success``.
    - The trial conversion (``_save_conversion``), after saving the plan.

    ``PendingChangeUnknown`` and Stripe errors reach every caller and are not
    cached, so the next request retries.
    """
    user = await get_user_by_id(user_id)
    customer_id = user.stripe_customer_id
    if not customer_id:
        # Short-circuit for users with no Stripe customer (admin-granted tiers,
        # BASIC-only users): skip the Stripe API calls entirely.
        return None
    pending = await PENDING_CHANGES.read(
        customer_id, lambda: _fetch_pending_subscription_change(customer_id)
    )
    if pending is None:
        return None
    return pending.tier, pending.effective_at, pending.billing_cycle


async def _fetch_pending_subscription_change(customer_id: str) -> PendingChange | None:

    priceable = (
        SubscriptionTier.BASIC,
        SubscriptionTier.PRO,
        SubscriptionTier.MAX,
        SubscriptionTier.BUSINESS,
    )
    # Gather monthly + yearly price IDs so a schedule whose next phase points
    # at a yearly price still resolves to the correct tier.
    monthly_prices, yearly_prices = await asyncio.gather(
        asyncio.gather(*[get_subscription_price_id(t, "monthly") for t in priceable]),
        asyncio.gather(*[get_subscription_price_id(t, "yearly") for t in priceable]),
    )
    price_to_tier: dict[str, SubscriptionTier] = {}
    price_to_cycle: dict[str, BillingCycle] = {}
    for t, pid in zip(priceable, monthly_prices):
        if pid:
            price_to_tier[pid] = t
            price_to_cycle[pid] = "monthly"
    for t, pid in zip(priceable, yearly_prices):
        if pid:
            price_to_tier[pid] = t
            price_to_cycle[pid] = "yearly"
    if not price_to_tier:
        logger.warning(
            "get_pending_subscription_change: no Stripe price IDs resolvable for"
            " BASIC/PRO/MAX/BUSINESS (PostHog fetch failed?); raising to bypass"
            " the None cache so the next request retries fresh"
        )
        raise PendingChangeUnknown(
            "Stripe price lookup failed; pending-change state cannot be determined"
        )

    sub = await _get_active_subscription(customer_id)
    if sub is None:
        return None
    fields = stripe_dict(sub)
    if fields.get("status") == "trialing" and (fields.get("metadata") or {}).get(
        "trial_enrollment_id"
    ):
        # A cancel-pending trial is not a paid plan with a downgrade queued.
        return None
    period_end = billing_period(fields).end
    if period_end is None:
        return None
    effective_at = datetime.fromtimestamp(period_end, tz=timezone.utc)
    if sub.cancel_at_period_end:
        return PendingChange(tier=SubscriptionTier.NO_TIER, effective_at=effective_at)
    if not sub.schedule:
        return None
    schedule_id = sub.schedule if isinstance(sub.schedule, str) else sub.schedule.id
    schedule = await stripe_call(
        stripe.SubscriptionSchedule.retrieve_async, schedule_id
    )
    next_phase = _next_phase_tier_and_start(schedule, price_to_tier, price_to_cycle)
    if next_phase is None:
        return None
    tier, starts_at, cycle = next_phase
    return PendingChange(tier=tier, effective_at=starts_at, billing_cycle=cycle)


def _next_phase_tier_and_start(
    schedule: stripe.SubscriptionSchedule,
    price_to_tier: dict[str, SubscriptionTier],
    price_to_cycle: dict[str, BillingCycle],
) -> tuple[SubscriptionTier, datetime, BillingCycle | None] | None:
    """Return ``(tier, start_datetime, billing_cycle)`` of the phase following the active one.

    ``billing_cycle`` is the cycle of the next-phase price (``"monthly"``/``"yearly"``)
    when resolvable, ``None`` for unconfigured/legacy prices. Same-tier yearly→monthly
    schedules need this so the UI can distinguish a cycle-only change (where
    ``pending_tier == current_tier``) from a real tier downgrade.

    Using the phase's own ``start_date`` (not the subscription's current_period_end)
    is correct even for schedules created outside this flow — a dashboard-authored
    schedule can have phase transitions at arbitrary timestamps.
    """
    now = int(time.time())
    for phase in schedule.phases or []:
        if not isinstance(phase.start_date, int) or phase.start_date <= now:
            continue
        items = phase.items or []
        if not items:
            continue
        price = items[0].price
        price_id = price if isinstance(price, str) else price.id
        if price_id in price_to_tier:
            return (
                price_to_tier[price_id],
                datetime.fromtimestamp(phase.start_date, tz=timezone.utc),
                price_to_cycle.get(price_id),
            )
        logger.warning(
            "next_phase_tier_and_start: unknown price %s on schedule %s",
            price_id,
            schedule.id,
        )
    return None


async def get_auto_top_up(user_id: str) -> AutoTopUpConfig:
    user = await get_user_by_id(user_id)

    if not user.top_up_config:
        return AutoTopUpConfig(threshold=0, amount=0)

    return AutoTopUpConfig.model_validate(user.top_up_config)


async def _resolve_cycle_for_price_id(price_id: str | None) -> BillingCycle | None:
    """Map a Stripe price ID back to its billing cycle via the LD price flag.

    Used by ``modify_stripe_subscription_for_tier`` to detect a same-tier
    cycle change (yearly→monthly downgrade vs monthly→yearly upgrade) before
    deciding between the immediate-proration path and the period-end schedule.
    Returns None when the price ID isn't configured for any tier+cycle (legacy
    or unconfigured price), which keeps the caller on the upgrade path.
    """
    if not price_id:
        return None
    priceable = (
        SubscriptionTier.BASIC,
        SubscriptionTier.PRO,
        SubscriptionTier.MAX,
        SubscriptionTier.BUSINESS,
    )
    monthly_prices, yearly_prices = await asyncio.gather(
        asyncio.gather(*[get_subscription_price_id(t, "monthly") for t in priceable]),
        asyncio.gather(*[get_subscription_price_id(t, "yearly") for t in priceable]),
    )
    if price_id in monthly_prices:
        return "monthly"
    if price_id in yearly_prices:
        return "yearly"
    return None


def _ld_price_key(tier: SubscriptionTier, billing_cycle: BillingCycle) -> str:
    """Compose the feature flag key for a tier+cycle.

    Monthly keeps the legacy ``<TIER>`` key (so a flag value flipped from
    monthly-only to also-yearly never breaks an older deploy that still reads
    only the monthly key). Yearly lives under ``<TIER>_YEARLY``.
    """
    if billing_cycle == "yearly":
        return f"{tier.value}_YEARLY"
    return tier.value


@cached(ttl_seconds=60, maxsize=16, cache_none=False)
async def get_subscription_price_id(
    tier: SubscriptionTier, billing_cycle: BillingCycle = "monthly"
) -> str | None:
    """Return Stripe Price ID for a tier+cycle from PostHog, cached 60s.

    Reads the ``copilot-tier-stripe-prices`` JSON flag and looks up:

    - Monthly: ``raw["<TIER>"]`` (e.g. ``raw["PRO"]``) — the existing key
      pre-yearly. Older deploys see this exact key, so adding yearly keys
      alongside it never breaks an in-flight rollout.
    - Yearly: ``raw["<TIER>_YEARLY"]`` (e.g. ``raw["PRO_YEARLY"]``). Yearly
      requests for a tier without a configured yearly key fail closed
      (return ``None``) instead of silently falling back to the monthly
      price.

    ``cache_none=False`` prevents a transient LD failure from caching ``None``
    and blocking subscription upgrades for the full 60-second TTL window.
    """
    raw = await get_feature_flag_value(
        Flag.COPILOT_TIER_STRIPE_PRICES.value, user_id="system", default=None
    )
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning(
            "Invalid LD value for copilot-tier-stripe-prices (expected JSON object): %r",
            raw,
        )
        return None
    price_id = raw.get(_ld_price_key(tier, billing_cycle))
    return price_id if isinstance(price_id, str) and price_id else None


_PRICEABLE_TIERS: tuple[SubscriptionTier, ...] = (
    SubscriptionTier.BASIC,
    SubscriptionTier.PRO,
    SubscriptionTier.MAX,
    SubscriptionTier.BUSINESS,
)


async def build_price_to_tier_map() -> dict[str, SubscriptionTier]:
    """Map every configured monthly+yearly Stripe price ID to its tier.

    Lets a yearly plan resolve back to the same tier as its monthly twin.
    Shared by the webhook sync and the periodic reconciliation sweep so both
    interpret Stripe prices identically.
    """
    prices = await asyncio.gather(
        *[get_subscription_price_id(t, "monthly") for t in _PRICEABLE_TIERS],
        *[get_subscription_price_id(t, "yearly") for t in _PRICEABLE_TIERS],
    )
    price_to_tier: dict[str, SubscriptionTier] = {}
    for t, pid in zip(_PRICEABLE_TIERS + _PRICEABLE_TIERS, prices):
        if pid:
            price_to_tier[pid] = t
    return price_to_tier


async def _expire_open_subscription_sessions(customer_id: str) -> None:
    await expire_other_subscription_checkouts(customer_id)


def _is_stripe_reconcilable(user: AppUser) -> bool:
    """True when Stripe is the authoritative source for this user's tier.

    A user is reconcilable (auto-downgradable) iff they have a Stripe customer
    and are not on ENTERPRISE. Manual/admin grants are modeled as a paid tier
    with no Stripe customer, or as ENTERPRISE — both are managed out-of-band and
    must never be auto-revoked by Stripe reconciliation.

    That model only holds while read paths never provision a customer: anything
    the billing page requests on load (``create_billing_portal_session``,
    ``list_invoices``) must return empty for a user without one, otherwise an
    admin grant becomes reconcilable and the sweep revokes it (SECRT-2770).
    """
    return (
        user.stripe_customer_id is not None
        and user.subscription_tier != SubscriptionTier.ENTERPRISE
    )


async def reconcile_stripe_tier_for_user(user_id: str) -> bool:
    """Make Stripe the source of truth for a single reconcilable user's tier.

    Bidirectional: sets the tier to the user's current active/trialing Stripe
    subscription, and DOWNGRADES to NO_TIER when no active sub exists. Never
    touches non-reconcilable rows (no Stripe customer, or ENTERPRISE). Returns
    True when the tier was changed.

    Routes through ``sync_subscription_from_stripe`` so the active-sub path
    shares the webhook's idempotency + "other active subs" downgrade guard.
    Does NOT create a Stripe customer — only checks existing ones.
    """
    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id or not _is_stripe_reconcilable(user):
        return False
    try:
        sub = await _get_active_subscription(user.stripe_customer_id)
    except Exception:
        logger.warning(
            "reconcile_stripe_tier_for_user: Stripe lookup failed for user %s",
            user_id[:8],
        )
        return False
    current_tier = user.subscription_tier or SubscriptionTier.NO_TIER
    if sub is not None:
        await sync_subscription_from_stripe(stripe_dict(sub))
        new_tier = (
            await get_user_by_id(user_id)
        ).subscription_tier or SubscriptionTier.NO_TIER
        if new_tier == current_tier:
            return False
        # Recorded (info + PostHog) only; ops alerting is aggregated by the
        # sweep's Discord system alert, not pinged per-user here.
        log_tier_reconciliation_discrepancy(
            user_id=user_id,
            stripe_customer_id=user.stripe_customer_id,
            previous_tier=current_tier,
            new_tier=new_tier,
            via="lazy-reconcile",
        )
        return True
    # No active/trialing sub — downgrade a reconcilable row to NO_TIER.
    if current_tier == SubscriptionTier.NO_TIER:
        return False
    await set_subscription_tier(user_id, SubscriptionTier.NO_TIER)
    log_tier_reconciliation_discrepancy(
        user_id=user_id,
        stripe_customer_id=user.stripe_customer_id,
        previous_tier=current_tier,
        new_tier=SubscriptionTier.NO_TIER,
        via="lazy-reconcile",
    )
    return True


async def sync_tier_from_checkout_session(data_object: dict) -> None:
    """Sync subscription tier from a checkout.session.completed event payload.

    Retrieves the Stripe subscription and calls sync_subscription_from_stripe so
    the tier is set immediately without waiting for customer.subscription.created.
    No-op when mode != "subscription" or subscription ID is absent.
    Raises stripe.StripeError if the subscription cannot be retrieved.
    """
    if data_object.get("mode") != "subscription":
        return
    sub_id = data_object.get("subscription")
    if not sub_id:
        return
    sub = await stripe_call(stripe.Subscription.retrieve_async, sub_id)
    await sync_subscription_from_stripe(stripe_dict(sub))


async def create_subscription_checkout(
    user_id: str,
    tier: SubscriptionTier,
    success_url: str,
    cancel_url: str,
    billing_cycle: BillingCycle = "monthly",
    datafast_visitor_id: str | None = None,
    datafast_session_id: str | None = None,
) -> str:
    """Create a Stripe Checkout Session for a subscription. Returns the redirect URL."""
    async with subscription_checkout_lock(user_id):
        return await _create_subscription_checkout(
            user_id,
            tier,
            success_url,
            cancel_url,
            billing_cycle,
            datafast_visitor_id,
            datafast_session_id,
        )


async def _create_subscription_checkout(
    user_id: str,
    tier: SubscriptionTier,
    success_url: str,
    cancel_url: str,
    billing_cycle: BillingCycle,
    datafast_visitor_id: str | None,
    datafast_session_id: str | None,
) -> str:
    # Past the auth cache, before a Stripe customer is made: closing expires
    # the open Checkouts, and a closed account must get none.
    await refuse_closed_account(user_id)
    price_id = await get_subscription_price_id(tier, billing_cycle)
    if not price_id:
        raise ValueError(f"Subscription not available for tier {tier.value}")
    customer_id = await get_stripe_customer_id(user_id)
    await _expire_open_subscription_sessions(customer_id)
    await ensure_no_unconverted_trial(user_id, customer_id)
    datafast = _datafast_metadata(datafast_visitor_id, datafast_session_id)
    destination = urlsplit(success_url)
    return_to = urlunsplit(
        ("", "", destination.path or "/", destination.query, destination.fragment)
    )
    session = await stripe_call(
        stripe.checkout.Session.create_async,
        customer=customer_id,
        mode="subscription",
        line_items=[{"price": price_id, "quantity": 1}],
        success_url=success_url,
        cancel_url=cancel_url,
        subscription_data={
            "metadata": {
                "user_id": user_id,
                "tier": tier.value,
                "billing_cycle": billing_cycle,
                **(
                    {"pro_activation_return_to": return_to}
                    if len(return_to) <= 500
                    and CHECKOUT_SESSION_ID_PLACEHOLDER not in return_to
                    else {}
                ),
                **datafast,
            },
            "billing_mode": CLASSIC_BILLING_MODE,
        },
        allow_promotion_codes=True,
        automatic_tax={"enabled": True},
        billing_address_collection="auto",
        customer_update={"address": "auto"},
        # Cards attached by a previous subscription-mode Checkout carry
        # allow_redisplay=limited; without "limited" in the filters Stripe
        # hides them and returning subscribers must re-enter card details.
        saved_payment_method_options={
            "payment_method_save": "enabled",
            "allow_redisplay_filters": ["always", "limited"],
        },
        metadata=datafast,
    )
    await expire_if_account_closed(user_id, session.id)
    if not session.url:
        # An empty checkout URL for a paid upgrade is always an error; surfacing it
        # as ValueError means the API handler returns 422 instead of silently
        # redirecting the client to an empty URL.
        raise ValueError("Stripe did not return a checkout session URL")
    return session.url


async def _cleanup_stale_subscriptions(customer_id: str, new_sub_id: str) -> None:
    """Best-effort cancel of any active subs for the customer other than new_sub_id.

    Called from the webhook handler after a new subscription becomes active. Failures
    are logged but not raised so a transient Stripe error doesn't crash the webhook —
    a periodic reconciliation job is the intended backstop for persistent drift.

    NOTE: until that reconcile job lands, a failure here means the user is silently
    billed for two simultaneous subscriptions. The error log below is intentionally
    `logger.exception` so it surfaces in Sentry with the customer/sub IDs needed to
    manually reconcile, and the metric `stripe_stale_subscription_cleanup_failed`
    is bumped so on-call can alert on persistent drift.
    TODO(#stripe-reconcile-job): replace this best-effort cleanup with a periodic
    reconciliation job that queries Stripe for customers with >1 active sub.
    """
    try:
        await _cancel_customer_subscriptions(customer_id, exclude_sub_id=new_sub_id)
    except stripe.StripeError:
        # Use exception() (not warning) so this surfaces as an error in Sentry —
        # any failure here means a paid-to-paid upgrade may have left the user
        # with two simultaneous active subscriptions.
        logger.exception(
            "stripe_stale_subscription_cleanup_failed: customer=%s new_sub=%s —"
            " user may be billed for two simultaneous subscriptions; manual"
            " reconciliation required",
            customer_id,
            new_sub_id,
        )


async def replaced_by_newer_plan(customer_id: str, subscription: dict) -> bool:
    """Whether the customer has an active or trialing plan created after this one.

    An older plan never replaces a newer one, even when a failed cleanup left
    it active. A trial cancelled to end at ``trial_end`` does not count: it
    ends without an invoice and never becomes a plan. Without a ``created``,
    nothing is treated as newer.
    """
    created = subscription.get("created")
    if not created:
        return False
    for status in ("active", "trialing"):
        subscriptions = await stripe_call(
            stripe.Subscription.list_async,
            customer=customer_id,
            status=status,
            limit=10,
        )
        async for other in stripe_list_items(subscriptions):
            if other["id"] == subscription["id"]:
                continue
            if status == "trialing" and stripe_dict(other).get("cancel_at_period_end"):
                continue
            if (stripe_dict(other).get("created") or 0) > created:
                return True
    return False


async def sync_subscription_from_stripe(
    stripe_subscription: dict, *, track_lifecycle: bool = True
) -> None:
    """Update User.subscriptionTier from a Stripe subscription object.

    Expected shape of stripe_subscription (subset of Stripe's Subscription object):
        customer: str                  — Stripe customer ID
        status:   str                  — "active" | "trialing" | "canceled" | ...
        id:       str                  — Stripe subscription ID
        items.data[].price.id: str     — Stripe price ID identifying the tier

    Every ``customer.subscription.*`` webhook and every trial transition ends
    up here, so this is also where the PostHog lifecycle properties are
    refreshed (in the background, from the customer's current state).
    ``track_lifecycle=False`` is for the periodic tier sweep, which would
    otherwise fan out one Stripe call per trial; the daily lifecycle sweep
    covers those users, the tier included. Nor is it refreshed for a cancel
    made by an account deletion: that would only update the PostHog person
    the erasure deletes.

    The payload is Stripe's latest word on the subscription, so afterwards
    the cached lookups the billing page reads (the active subscription and
    any pending change) are dropped on every worker, whether or not the tier
    changed: a cancellation or downgrade scheduled in Stripe changes neither.
    Only afterwards: saving the tier can change Stripe too (a rejected trial
    is canceled), and a read in between would cache the state before that.
    """
    customer_id = stripe_subscription.get("customer")
    try:
        await _sync_subscription_tier_from_stripe(stripe_subscription)
    finally:
        if isinstance(customer_id, str) and customer_id:
            await invalidate_billing_lookups(customer_id)
    if track_lifecycle and not is_account_deletion_cancellation(stripe_subscription):
        schedule_posthog_lifecycle_sync(
            stripe_customer_id=stripe_subscription.get("customer")
        )


async def _sync_subscription_tier_from_stripe(stripe_subscription: dict) -> None:
    customer_id = stripe_subscription.get("customer")
    if not customer_id:
        logger.warning(
            "sync_subscription_from_stripe: missing 'customer' field in event, "
            "skipping (keys: %s)",
            list(stripe_subscription.keys()),
        )
        return
    user = await User.prisma().find_first(where={"stripeCustomerId": customer_id})
    if not user:
        logger.warning(
            "sync_subscription_from_stripe: no user for customer %s", customer_id
        )
        return
    # Cross-check: if the subscription carries a metadata.user_id (set during
    # Checkout Session creation), verify it matches the user we found via
    # stripeCustomerId.  A mismatch indicates a customer↔user mapping
    # inconsistency — updating the wrong user's tier would be a data-corruption
    # bug, so we log loudly and bail out.  Absence of metadata.user_id (e.g.
    # subscriptions created outside the Checkout flow) is not an error — we
    # simply skip the check and proceed with the customer-ID-based lookup.
    metadata = stripe_subscription.get("metadata") or {}
    metadata_user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
    if metadata_user_id and metadata_user_id != user.id:
        logger.error(
            "sync_subscription_from_stripe: metadata.user_id=%s does not match"
            " user.id=%s found via stripeCustomerId=%s — refusing to update tier"
            " to avoid corrupting the wrong user's subscription state",
            metadata_user_id,
            user.id,
            customer_id,
        )
        return
    # ENTERPRISE tiers are admin-managed. Never let a Stripe webhook flip an
    # ENTERPRISE user to a different tier — if a user on ENTERPRISE somehow has
    # a self-service Stripe sub, it's a data-consistency issue for an operator,
    # not something the webhook should automatically "fix".
    # Prisma returns the enum column as a plain str at runtime, so coerce to the
    # enum before any `.value` access (e.g. the upgrade analytics event below).
    current_tier = SubscriptionTier(user.subscriptionTier or SubscriptionTier.NO_TIER)
    if current_tier == SubscriptionTier.ENTERPRISE:
        logger.warning(
            "sync_subscription_from_stripe: refusing to overwrite ENTERPRISE tier"
            " for user %s (customer %s); event status=%s",
            user.id,
            customer_id,
            stripe_subscription.get("status", ""),
        )
        return
    new_sub_id = stripe_subscription.get("id", "")
    if not new_sub_id:
        return
    # Webhook payloads can be stale. Only current Stripe state changes access.
    stripe_subscription = stripe_dict(
        await stripe_call(stripe.Subscription.retrieve_async, new_sub_id)
    )
    subscription_activation.verify_subscription_owner(user, stripe_subscription)
    metadata = stripe_subscription.get("metadata") or {}
    status = stripe_subscription.get("status", "")
    enrollment = await get_subscription_trial(user.id)
    owns_trial = enrollment is not None and (
        enrollment.subscription_id == new_sub_id
        or (
            not enrollment.subscription_id
            and enrollment.converted_at is None
            and stripe_subscription.get("trial_end") is not None
        )
    )
    if metadata.get("trial_enrollment_id") or owns_trial:
        trial_result = await subscription_trial_stripe.reconcile_trial_subscription(
            user.id, new_sub_id
        )
        if trial_result is None:
            raise ValueError("Stripe trial is missing its matching enrollment")
        stripe_subscription, trial_tier = trial_result
        status = stripe_subscription.get("status", "")
        if trial_tier is not None:
            invalidate_subscription_caches(user.id)
            return
    price_id = ""
    if status == "active" and await replaced_by_newer_plan(
        customer_id, stripe_subscription
    ):
        # Paying an old past-due plan revives it next to the plan that
        # replaced it. Keep the newer plan and its tier; end this one.
        from backend.data.subscription_payment_failure import (  # local import avoids circular
            end_revived_plan,
        )

        await end_revived_plan(new_sub_id)
        return
    if status in ("active", "trialing"):
        price_id = ""
        items = stripe_subscription.get("items", {}).get("data", [])
        if items:
            price_id = items[0].get("price", {}).get("id", "")
        price_to_tier = await build_price_to_tier_map()
        matched = price_to_tier.get(price_id) if price_id else None
        if (
            matched is None
            and enrollment is not None
            and enrollment.converted_at is not None
            and enrollment.subscription_id == new_sub_id
        ):
            async with transaction() as tx:
                target = await subscription_activation.accepted_conversion_target(
                    enrollment, stripe_subscription, tx
                )
            if target:
                matched = target[0]
        if matched is not None:
            tier = matched
        else:
            # Unknown or unconfigured price ID — preserve the user's current tier
            # rather than defaulting to BASIC. This prevents accidental downgrades
            # during a price migration or when LD flags are not yet configured.
            logger.warning(
                "sync_subscription_from_stripe: unknown price %s for customer %s,"
                " preserving current tier",
                price_id,
                customer_id,
            )
            return
    else:
        # A subscription was cancelled or ended. DO NOT unconditionally downgrade
        # to BASIC — Stripe does not guarantee webhook delivery order, so a
        # `customer.subscription.deleted` for the OLD sub can arrive after we've
        # already processed `customer.subscription.created` for a new paid sub.
        # Ask Stripe whether any OTHER active/trialing subs exist for this
        # customer; if they do, keep the user's current tier (the other sub's
        # own event will/has already set the correct tier).
        try:
            other_subs_active, other_subs_trialing = await asyncio.gather(
                stripe_call(
                    stripe.Subscription.list_async,
                    customer=customer_id,
                    status="active",
                    limit=10,
                ),
                stripe_call(
                    stripe.Subscription.list_async,
                    customer=customer_id,
                    status="trialing",
                    limit=10,
                ),
            )
        except stripe.StripeError:
            logger.warning(
                "sync_subscription_from_stripe: could not verify other active"
                " subs for customer %s on cancel event %s; preserving current"
                " tier to avoid an unsafe downgrade",
                customer_id,
                new_sub_id,
            )
            return
        # Filter out the cancelled subscription to check if other active subs
        # exist. When new_sub_id is empty (malformed event with no 'id' field),
        # we cannot safely exclude any sub — preserve current tier to avoid
        # an unsafe downgrade on a malformed webhook payload.
        if not new_sub_id:
            logger.warning(
                "sync_subscription_from_stripe: cancel event missing 'id' field"
                " for customer %s; preserving current tier",
                customer_id,
            )
            return
        other_active_ids = {sub["id"] for sub in other_subs_active.data} - {new_sub_id}
        other_trialing_ids = {sub["id"] for sub in other_subs_trialing.data} - {
            new_sub_id
        }
        still_has_active_sub = bool(other_active_ids or other_trialing_ids)
        if still_has_active_sub:
            logger.info(
                "sync_subscription_from_stripe: sub %s cancelled but customer %s"
                " still has another active sub; keeping tier %s",
                new_sub_id,
                customer_id,
                current_tier.value,
            )
            return
        tier = SubscriptionTier.NO_TIER
    if tier in subscription_activation.PAID_CONVERSION_TIERS:
        if status != "active":
            return
        async with transaction() as tx:
            locked_user = await subscription_activation.lock_activation_user(
                user.id, tx
            )
            if locked_user.subscriptionTier == SubscriptionTier.ENTERPRISE:
                return
            # Refetch after acquiring the lock so competing deliveries cannot
            # publish an older snapshot over a newer reconciliation.
            current = stripe_dict(
                await stripe_call(stripe.Subscription.retrieve_async, new_sub_id)
            )
            if (
                current.get("items", {}).get("data", [{}])[0].get("price", {}).get("id")
                != price_id
            ):
                raise ValueError(
                    "Subscription changed during activation reconciliation"
                )
            if not await subscription_activation.publish_initial_pro_activation(
                locked_user, current, price_id, tx
            ):
                return
            if locked_user.subscriptionTier != tier:
                await tx.user.update(
                    where={"id": user.id},
                    data={"subscriptionTier": tier, "subscriptionEndedAt": None},
                )
        invalidate_subscription_caches(user.id)
        if locked_user.subscriptionTier != tier:
            await _cleanup_stale_subscriptions(customer_id, new_sub_id)
            if is_tier_upgrade(SubscriptionTier(locked_user.subscriptionTier), tier):
                _track_billing_event(
                    PostHogEvent.SUBSCRIPTION_CHANGED,
                    user.id,
                    {
                        "change_type": "upgrade",
                        "previous_subscription_tier": locked_user.subscriptionTier,
                        "subscription_tier": tier.value,
                        "billing_cycle": metadata.get("billing_cycle"),
                    },
                )
        return
    # Idempotency: Stripe retries webhooks on delivery failure, and several event
    # types map to the same final tier. Skip the DB write + cache invalidation
    # when the tier is already correct to avoid redundant writes on replay.
    if current_tier == tier:
        return
    # When a new subscription becomes active (e.g. paid-to-paid tier upgrade
    # via a fresh Checkout Session), cancel any OTHER active subscriptions for
    # the same customer so the user isn't billed twice. We do this in the
    # webhook rather than the API handler so that abandoning the checkout
    # doesn't leave the user without a subscription.
    # IMPORTANT: this runs AFTER the idempotency check above so that webhook
    # replays for an already-applied event do NOT trigger another cleanup round
    # (which could otherwise cancel a legitimately new subscription the user
    # signed up for between the original event and its replay).
    if status in ("active", "trialing") and new_sub_id:
        # NOTE: paid-to-paid upgrade race (e.g. PRO → BUSINESS):
        # _cleanup_stale_subscriptions cancels the old PRO sub before
        # set_subscription_tier writes BUSINESS to the DB.  If Stripe delivers
        # the PRO `customer.subscription.deleted` event concurrently and it
        # processes after the PRO cancel but before set_subscription_tier
        # commits, the user could momentarily appear as BASIC in the DB.
        # This window is very short in practice (two sequential awaits),
        # but is a known limitation of the current webhook-driven approach.
        # A future improvement would be to write the new tier first, then
        # cancel the old sub.
        await _cleanup_stale_subscriptions(customer_id, new_sub_id)
    await set_subscription_tier(user.id, tier, track_lifecycle=False)
    if is_tier_upgrade(current_tier, tier):
        billing_cycle = (
            metadata.get("billing_cycle") if isinstance(metadata, dict) else None
        )
        _track_billing_event(
            PostHogEvent.SUBSCRIPTION_CHANGED,
            user.id,
            {
                "change_type": "upgrade",
                "previous_subscription_tier": current_tier.value,
                "subscription_tier": tier.value,
                "billing_cycle": billing_cycle,
            },
        )


async def sync_subscription_schedule_from_stripe(stripe_schedule: dict) -> None:
    """Sync the DB tier from a ``subscription_schedule.*`` webhook event.

    Stripe fires ``subscription_schedule.released`` / ``.completed`` /
    ``.updated`` when a schedule advances phases or is detached. The regular
    ``customer.subscription.updated`` webhook with the new price covers the
    phase transition in most cases, but listening to schedule events is a
    safety net that also catches releases done via the Stripe dashboard.

    The schedule payload doesn't carry the active price directly — it carries
    a ``subscription`` id that we look up to get the current item.

    Webhook-ordering safety: we deliberately funnel both event sources through
    ``sync_subscription_from_stripe`` so they share one code path and one DB
    write. That function is idempotent — it no-ops when ``current_tier ==
    tier`` — so concurrent or out-of-order deliveries of
    ``subscription_schedule.*`` and ``customer.subscription.updated`` converge
    to the same DB state regardless of which arrives first.
    """
    # When a schedule is released, Stripe clears `subscription` and moves the id
    # to `released_subscription`. Fall back to that so `.released` events — the
    # main reason we listen to schedule webhooks as a safety net — are processed.
    sub_id = stripe_schedule.get("subscription") or stripe_schedule.get(
        "released_subscription"
    )
    if not isinstance(sub_id, str) or not sub_id:
        logger.warning(
            "sync_subscription_schedule_from_stripe: no 'subscription' id; skipping"
        )
        return
    try:
        sub = await stripe_call(stripe.Subscription.retrieve_async, sub_id)
    except stripe.StripeError:
        logger.warning(
            "sync_subscription_schedule_from_stripe: failed to retrieve sub %s",
            sub_id,
        )
        return
    await sync_subscription_from_stripe(stripe_dict(sub))


def _invoice_subscription_id(invoice: dict) -> str:
    """Resolve the subscription ID from a Stripe Invoice payload.

    Stripe API ≥2025-04-01 deprecated the top-level ``invoice.subscription``
    field; subscription invoices now carry it at
    ``invoice.parent.subscription_details.subscription``. Read the new path
    first and fall back to the legacy field so older API versions still work.
    Returns "" when neither is set (one-off invoices, etc.).
    """
    parent = invoice.get("parent") or {}
    if isinstance(parent, dict):
        details = parent.get("subscription_details") or {}
        if isinstance(details, dict):
            new_sub = details.get("subscription")
            if isinstance(new_sub, str) and new_sub:
                return new_sub
    legacy = invoice.get("subscription")
    return legacy if isinstance(legacy, str) and legacy else ""


TIER_RECONCILIATION_DISCREPANCY_EVENT = PostHogEvent.SUBSCRIPTION_TIER_RECONCILED


def log_tier_reconciliation_discrepancy(
    *,
    user_id: str,
    stripe_customer_id: str | None,
    previous_tier: SubscriptionTier,
    new_tier: SubscriptionTier,
    via: str,
) -> str:
    """Record a Stripe<->DB tier discrepancy that reconciliation corrected.

    Emits an INFO log + a PostHog event so the rate of discrepancies is trended.
    Ops alerting is handled in aggregate by the sweep's Discord system alert
    (:func:`_alert_sweep_discrepancies`) — one ping with the affected user-id
    list + counts, rather than a per-user Sentry event. Returns the direction.
    """
    direction = "upgrade" if is_tier_upgrade(previous_tier, new_tier) else "downgrade"
    logger.info(
        "Stripe tier reconciliation %s for user %s (%s -> %s, via %s)",
        direction,
        user_id[:8],
        previous_tier.value,
        new_tier.value,
        via,
    )
    _track_billing_event(
        TIER_RECONCILIATION_DISCREPANCY_EVENT,
        user_id,
        {
            "direction": direction,
            "previous_subscription_tier": previous_tier.value,
            "subscription_tier": new_tier.value,
            "via": via,
            "stripe_customer_id": stripe_customer_id,
        },
    )
    return direction


async def alert_tier_reconciliation_discrepancy(message: str) -> None:
    """Best-effort ops alert to the platform Discord channel. Never raises so a
    Discord outage can't break reconciliation — but a delivery failure is logged
    at ERROR (→ Sentry) so a broken bot token surfaces loudly instead of leaving
    ops blind. Discord is the primary alert surface; this is the fallback."""
    try:
        await discord_send_alert(message, DiscordChannel.PLATFORM)
    except Exception:
        # Discord delivery failed (bad token / channel / gateway timeout) — log
        # the FULL alert content at ERROR so Sentry carries the same payload the
        # Discord message would have, and ops isn't left blind.
        logger.error(
            "Discord reconciliation alert delivery FAILED — ops NOT notified via "
            "Discord; full alert content follows:\n%s",
            message,
            exc_info=True,
        )


def _track_billing_event(
    event: PostHogEvent,
    distinct_id: str,
    properties: dict[str, Any],
    *,
    dedup_key: str | None = None,
) -> None:
    # The shared client, never the posthog module's globals: another library
    # (graphiti-core) configures those for its own telemetry (SECRT-2710).
    posthog_client.capture(distinct_id, event, properties, dedup_key=dedup_key)


async def _track_subscription_payment_success(user: User, invoice: dict) -> None:
    if posthog_client.get_posthog_client() is None:
        return

    try:
        metadata = _invoice_subscription_metadata(invoice)
        tier = (
            metadata.get("tier")
            or SubscriptionTier(user.subscriptionTier or SubscriptionTier.NO_TIER).value
        )
        billing_cycle = metadata.get("billing_cycle") or (
            await get_user_billing_cycle(user.id) or "monthly"
        )

        _track_billing_event(
            PostHogEvent.PAYMENT_SUCCEEDED,
            user.id,
            {
                "subscription_tier": tier,
                "billing_cycle": billing_cycle,
                "amount_cents": invoice.get("amount_paid"),
                "currency": invoice.get("currency"),
            },
            # One invoice is one payment: Stripe delivers both
            # invoice.payment_succeeded and invoice_payment.paid for it, and
            # redelivers either on a failed handler, so the revenue sum would
            # count it twice without this.
            dedup_key=invoice.get("id") or None,
        )
    except Exception:
        logger.warning(
            "handle_subscription_payment_success: failed to track payment event"
            " for user %s",
            user.id,
            exc_info=True,
        )


def _invoice_subscription_metadata(invoice: dict) -> dict:
    subscription_details = invoice.get("subscription_details")
    if not isinstance(subscription_details, dict):
        parent = invoice.get("parent") or {}
        if isinstance(parent, dict):
            subscription_details = parent.get("subscription_details")

    if not isinstance(subscription_details, dict):
        return {}

    metadata = subscription_details.get("metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


async def handle_subscription_payment_success(invoice: dict) -> None:
    """Optionally grant AutoGPT credits equal to the paid Stripe invoice amount.

    Gated behind ``settings.config.enable_subscription_credit_grant`` which
    is OFF by default — Pro Monthly subscribers should not receive a matching
    automation-credit grant on every invoice, and prorated upgrade invoices
    were producing surprise grants (each fresh invoice id slipped past the
    per-invoice idempotency key). The handler stays wired into the webhook
    so the config can be flipped on per environment if/when product wants
    "$ paid == $ in AutoGPT balance"; turning it on without first revisiting
    proration/renewal accounting will reintroduce the same surprise grants.

    When enabled, grants ``invoice.amount_paid`` cents keyed by ``invoice_id``
    so Stripe webhook retries for the *same* invoice don't double-grant.
    Distinct invoices (e.g. prorated upgrade + monthly cycle) are *not*
    deduplicated against each other — that's an intentional behaviour of the
    paid-invoice grant, not a bug, and is why the flag should stay off until
    the accounting model around proration is settled.

    Skipped (even when the flag is on):
    - Non-subscription invoices (no ``subscription`` field).
    - Zero-amount invoices (e.g. card-validation checks, $0 trials).
    - ENTERPRISE users (admin-managed; they don't pay via self-service).
    - Invoices covered from balance by the failure handler.
    """
    customer_id = invoice.get("customer")
    if not customer_id:
        logger.warning(
            "handle_subscription_payment_success: missing customer in invoice; skipping"
        )
        return
    sub_id = _invoice_subscription_id(invoice)
    if not sub_id:
        # Non-subscription invoices (one-off invoices, etc.) — no credit grant.
        return
    # A paid invoice can start a new period (a renewal, a plan's first
    # charge). Nothing below changes Stripe, so dropping the billing page's
    # cached lookups now is as good as after; it doesn't wait for the
    # customer.subscription.updated webhook that usually follows.
    await invalidate_billing_lookups(customer_id)
    user = await User.prisma().find_first(where={"stripeCustomerId": customer_id})
    if not user:
        logger.warning(
            "handle_subscription_payment_success: no user for customer %s",
            customer_id,
        )
        return
    if (
        user.subscriptionTier or SubscriptionTier.NO_TIER
    ) == SubscriptionTier.ENTERPRISE:
        logger.warning(
            "handle_subscription_payment_success: skipping ENTERPRISE user %s"
            " (customer %s) — tier is admin-managed",
            user.id,
            customer_id,
        )
        return

    current_subscription = await stripe_call(stripe.Subscription.retrieve_async, sub_id)
    await sync_subscription_from_stripe(stripe_dict(current_subscription))

    amount_paid: int = invoice.get("amount_paid", 0)
    invoice_id: str = invoice.get("id", "")
    if amount_paid <= 0 or not invoice_id:
        return

    # Skip when ``handle_subscription_payment_failure`` already covered this
    # invoice from the user's balance and marked it paid out of band — the
    # balance was debited there, granting matching credits here would reverse
    # the debit and give the user a free billing period.
    # Before Stripe API 2025-03-31.basil the invoice says so itself, as our
    # webhook endpoint's do; from basil on only its expanded payments do.
    # Where it says nothing, the wallet record decides.
    if paid_outside_stripe(invoice) or await invoice_paid_from_wallet(
        user.id, invoice_id
    ):
        logger.info(
            f"handle_subscription_payment_success: skipping invoice {invoice_id}"
            f" for user {user.id} (covered by balance in failure handler)"
        )
        return

    await _track_subscription_payment_success(user, invoice)

    if not settings.config.enable_subscription_credit_grant:
        logger.debug(
            "handle_subscription_payment_success: credit grant disabled by config"
            " for user %s (invoice %s, sub %s); skipping",
            user.id,
            invoice_id,
            sub_id,
        )
        return

    try:
        await UserCredit()._add_transaction(
            user_id=user.id,
            amount=amount_paid,
            transaction_type=CreditTransactionType.GRANT,
            transaction_key=f"INVOICE-{invoice_id}",
            metadata=SafeJson(
                {
                    "stripe_customer_id": customer_id,
                    "stripe_subscription_id": sub_id,
                    "stripe_invoice_id": invoice_id,
                    "billing_reason": invoice.get("billing_reason", ""),
                    "reason": "subscription_invoice_paid",
                }
            ),
        )
        logger.info(
            "handle_subscription_payment_success: granted %d credits to user %s"
            " for invoice %s (sub %s)",
            amount_paid,
            user.id,
            invoice_id,
            sub_id,
        )
    except UniqueViolationError:
        # Idempotency key collision — Stripe retried this invoice's webhook and
        # we already granted the credits. Safe to ignore.
        return


async def admin_get_user_history(
    page: int = 1,
    page_size: int = 20,
    search: str | None = None,
    transaction_filter: CreditTransactionType | None = None,
    include_inactive: bool = False,
) -> UserHistoryResponse:

    if page < 1 or page_size < 1:
        raise ValueError("Invalid pagination input")

    where_clause: CreditTransactionWhereInput = {}
    # Off by default so phantom rows from abandoned Stripe checkouts aren't surfaced.
    if not include_inactive:
        where_clause["isActive"] = True
    if transaction_filter:
        where_clause["type"] = transaction_filter
    if search:
        # Matched in SQL: the ledger has no relation to User to filter through.
        keys, total = await search_history_keys(
            search,
            include_inactive=include_inactive,
            transaction_filter=transaction_filter,
            skip=(page - 1) * page_size,
            take=page_size,
        )
        transactions = await _transactions_by_key(keys)
    else:
        transactions = await CreditTransaction.prisma().find_many(
            where=where_clause,
            skip=(page - 1) * page_size,
            take=page_size,
            order={"createdAt": "desc"},
        )
        total = await CreditTransaction.prisma().count(where=where_clause)
    total_pages = (total + page_size - 1) // page_size
    # None for an account that was deleted: its ledger rows stay.
    emails = await user_emails(tx.userId for tx in transactions)

    history = []
    for tx in transactions:
        admin_id = ""
        admin_email = ""
        reason = ""

        metadata: dict = cast(dict, tx.metadata) or {}

        if metadata:
            admin_id = metadata.get("admin_id")
            admin_email = (
                (await get_user_email_by_id(admin_id) or f"Unknown Admin: {admin_id}")
                if admin_id
                else ""
            )
            # Older _top_up_credits rows wrap reason as {"reason": {"reason": "..."}};
            # unwrap so the dashboard column shows the plain string.
            raw_reason = metadata.get("reason", "No reason provided")
            if isinstance(raw_reason, dict):
                raw_reason = raw_reason.get("reason", "No reason provided")
            reason = str(raw_reason)

        user_credit_model = await get_user_credit_model(tx.userId)
        balance, _ = await user_credit_model._get_credits(tx.userId)

        history.append(
            UserCreditTransactionAdminView(
                transaction_key=tx.transactionKey,
                transaction_time=tx.createdAt,
                transaction_type=tx.type,
                amount=tx.amount,
                current_balance=balance,
                running_balance=tx.runningBalance or 0,
                user_id=tx.userId,
                user_email=emails.get(tx.userId),
                reason=reason,
                admin_email=admin_email,
                extra_data=str(metadata),
            )
        )
    return UserHistoryResponse(
        history=history,
        pagination=Pagination(
            total_items=total,
            total_pages=total_pages,
            current_page=page,
            page_size=page_size,
        ),
    )


async def _transactions_by_key(
    keys: list[tuple[str, str]],
) -> list[CreditTransaction]:
    """The rows for (transaction key, user ID) pairs, in the pairs' order."""
    if not keys:
        return []
    rows = await CreditTransaction.prisma().find_many(
        where={"OR": [{"transactionKey": key, "userId": uid} for key, uid in keys]}
    )
    by_key = {(row.transactionKey, row.userId): row for row in rows}
    return [by_key[key] for key in keys if key in by_key]


# Limits for credit-transaction CSV export. Window cap matches a typical
# finance-month query; row cap protects the API from accidental wide pulls
# (one big tenant can easily exceed 100k rows in 90 days).
CREDIT_EXPORT_MAX_DAYS = 90
CREDIT_EXPORT_MAX_ROWS = 100_000


async def admin_export_user_history(
    start: datetime,
    end: datetime,
    transaction_type: CreditTransactionType | None = None,
    user_id: str | None = None,
    include_inactive: bool = False,
) -> list[UserCreditTransactionAdminView]:
    """Return all CreditTransactions in the [start, end] window for export.

    Caps the window at CREDIT_EXPORT_MAX_DAYS and the row count at
    CREDIT_EXPORT_MAX_ROWS — callers should validate the window before calling
    so the user sees a 4xx instead of a silently truncated CSV.

    By default filters out `isActive=False` rows (e.g. abandoned Stripe
    checkouts whose `runningBalance` snapshot never advanced the user's real
    balance).  Pass `include_inactive=True` to surface them when debugging
    why a checkout never completed.
    """
    # Normalize naive datetimes to UTC so direct API callers that send
    # `2026-01-01T00:00:00` (no tz) don't trip a TypeError when subtracted
    # against an aware `2026-01-31T00:00:00Z` partner.
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    if end < start:
        raise ValueError("end must be >= start")
    # Compare timedeltas directly so 90d + any sub-day remainder still trips
    # the cap (.days truncates fractional days and was letting ~91d through).
    if (end - start) > timedelta(days=CREDIT_EXPORT_MAX_DAYS):
        raise ValueError(
            f"Export window must be <= {CREDIT_EXPORT_MAX_DAYS} days "
            f"(got {(end - start).total_seconds() / 86400:.2f} days)"
        )

    where: CreditTransactionWhereInput = {
        "createdAt": {"gte": start, "lte": end},
    }
    if transaction_type:
        where["type"] = transaction_type
    if user_id:
        where["userId"] = user_id
    if not include_inactive:
        where["isActive"] = True

    # Fetch one over the cap and reject — avoids the TOCTOU race a separate
    # count() + take=cap pair would have if rows land between the two queries.
    transactions = await CreditTransaction.prisma().find_many(
        where=where,
        order={"createdAt": "desc"},
        take=CREDIT_EXPORT_MAX_ROWS + 1,
    )
    if len(transactions) > CREDIT_EXPORT_MAX_ROWS:
        raise ValueError(
            f"Export would return more than {CREDIT_EXPORT_MAX_ROWS} rows; "
            "narrow the window or add filters."
        )

    # None for an account that was deleted: its ledger rows stay.
    emails = await user_emails(tx.userId for tx in transactions)
    admin_id_to_email: dict[str, str] = {}

    async def _resolve_admin_email(admin_id: str) -> str:
        if admin_id in admin_id_to_email:
            return admin_id_to_email[admin_id]
        email = await get_user_email_by_id(admin_id) or ""
        admin_id_to_email[admin_id] = email
        return email

    history: list[UserCreditTransactionAdminView] = []
    for tx in transactions:
        metadata: dict = cast(dict, tx.metadata) or {}
        admin_id = metadata.get("admin_id") or ""
        admin_email = await _resolve_admin_email(admin_id) if admin_id else ""
        # _top_up_credits writes reason as {"reason": "..."}; unwrap so the CSV
        # column carries a plain string regardless of source.
        raw_reason = metadata.get("reason", "") if metadata else ""
        if isinstance(raw_reason, dict):
            raw_reason = raw_reason.get("reason", "")
        reason = str(raw_reason) if raw_reason is not None else ""
        history.append(
            UserCreditTransactionAdminView(
                transaction_key=tx.transactionKey,
                transaction_time=tx.createdAt,
                transaction_type=tx.type,
                amount=tx.amount,
                running_balance=tx.runningBalance or 0,
                user_id=tx.userId,
                user_email=emails.get(tx.userId),
                reason=reason,
                admin_email=admin_email,
            )
        )
    return history


# A forecast needs enough history to mean anything; below this the alert says
# the balance is low without inventing a run-out date.
SPEND_WINDOW_DAYS = 7
MIN_SPEND_TRANSACTIONS = 3


async def get_recent_daily_spend(user_id: str, days: int = SPEND_WINDOW_DAYS) -> float:
    """Mean daily spend in credit-cents over the last `days`, or 0.0.

    The runway forecast used to divide the balance by the cost of the single
    transaction that happened to cross the threshold, so a one-cent charge
    against a five-credit balance produced a run-out date more than a year
    out — inside an email whose whole point is that the balance is nearly
    gone. This reads what the account actually spends.

    Returns 0.0 when there is too little history to forecast from; the caller
    omits the forecast rather than publishing one built from noise.
    """
    since = datetime.now(tz=timezone.utc) - timedelta(days=days)
    try:
        rows = await query_raw_with_schema(
            """
            SELECT COALESCE(SUM(ABS("amount")), 0) AS spent, COUNT(*) AS txns
            FROM {schema_prefix}"CreditTransaction"
            WHERE "userId" = $1
              AND "type" = 'USAGE'
              AND "createdAt" >= ($2::timestamptz AT TIME ZONE 'UTC')
            """,
            user_id,
            since,
        )
    except Exception:
        logger.warning(
            "Could not read recent spend for user %s; omitting the forecast",
            user_id,
            exc_info=True,
        )
        return 0.0
    if not rows or int(rows[0]["txns"] or 0) < MIN_SPEND_TRANSACTIONS:
        return 0.0
    return float(rows[0]["spent"] or 0) / days
