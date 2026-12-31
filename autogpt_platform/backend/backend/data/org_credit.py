"""Org-level credit operations.

Mirrors the UserCreditBase pattern but operates on OrgBalance and
OrgCreditTransaction tables instead of UserBalance and CreditTransaction.

All balance mutations use atomic SQL to prevent race conditions.
"""

import logging
from datetime import datetime, timezone

import stripe
from prisma.enums import CreditTransactionType
from prisma.errors import DataError
from prisma.types import OrgCreditTransactionWhereInput
from pydantic import BaseModel

from backend.data.credit import (
    DisabledUserCredit,
    InvoiceListItem,
    UsageTransactionMetadata,
    UserCreditBase,
    get_user_credit_model,
    repeats_the_charge,
    settings,
)
from backend.data.credit_history import get_credit_history
from backend.data.credit_history.charge_filter import EVERY_CHARGE, ChargeFilter
from backend.data.db import prisma
from backend.data.db_errors import UNIQUE_VIOLATION, sqlstate
from backend.data.model import RefundRequest, TransactionHistory
from backend.data.onboarding_steps import OnboardingStep
from backend.data.spend_view import SpendView
from backend.data.stripe_client import stripe_call
from backend.util.cache import cached
from backend.util.exceptions import InsufficientBalanceError
from backend.util.json import SafeJson, dumps

logger = logging.getLogger(__name__)


class _BalanceResult(BaseModel):
    balance: int


@cached(maxsize=1000, ttl_seconds=60, shared_cache=True)
async def _personal_org_owner(org_id: str) -> str | None:
    """Owner user id when *org_id* is a personal org, else None.

    Short TTL because org conversion (personal → team) flips isPersonal;
    a stale minute of owner-ledger billing after conversion is acceptable.
    """
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None or not org.isPersonal:
        return None
    member = await prisma.orgmember.find_first(where={"orgId": org_id, "isOwner": True})
    return member.userId if member else None


async def get_personal_org_owner(org_id: str) -> str | None:
    """Public accessor for the cached personal-org owner lookup."""
    return await _personal_org_owner(org_id)


def forget_personal_org_owner(org_id: str) -> None:
    """Drop the cached lookup, for an org that has just stopped being personal.

    Best effort: until the entry expires, new runs bill the owner's own wallet.
    """
    try:
        _personal_org_owner.cache_delete(org_id)
    except Exception:
        logger.warning(
            f"Could not drop the cached owner of org {org_id}", exc_info=True
        )


async def get_org_credits(org_id: str) -> int:
    """Get the current credit balance for an organization.

    Personal orgs report the owner's wallet balance — see
    :func:`spend_org_credits` for why the ledgers must be one.
    """
    if not settings.config.enable_credit:
        return await DisabledUserCredit().get_credits()
    owner_id = await _personal_org_owner(org_id)
    if owner_id is not None:
        credit_model = await get_user_credit_model(owner_id)
        return await credit_model.get_credits(owner_id)
    balance = await prisma.orgbalance.find_unique(where={"orgId": org_id})
    return balance.balance if balance else 0


async def spend_org_credits(
    org_id: str,
    user_id: str,
    amount: int,
    team_id: str | None = None,
    metadata: dict | None = None,
    fail_insufficient_credits: bool = True,
    transaction_key: str | None = None,
) -> int:
    """Atomically spend credits from the org balance.

    PERSONAL orgs bill the owner's user wallet instead: Stripe top-ups,
    grants, refunds, and auto-top-up all land on the user ledger (org
    top-ups don't exist yet), so debiting the migration-seeded OrgBalance
    copy would drift the two ledgers apart — a paying user's runs would
    fail on a stale org balance no payment can replenish.

    ``amount < 0`` is a refund (post-flight reconciliation crediting an
    overcharge back); ``amount == 0`` is a no-op returning the balance.
    ``fail_insufficient_credits=False`` lets a positive spend push the
    balance negative instead of raising — reconciliation records real
    provider debt rather than leaking it.

    The balance change and its ledger row are one statement, so they land or
    fail together: a debit guarded by ``WHERE balance >= amount`` that
    matches no row records nothing. *transaction_key*, minted once per charge
    by the caller and sent again with it, keys the row
    (`UserCreditBase.spend_credits`): a spend whose key is already in the
    ledger fails on its primary key, rolling its own debit back, and returns
    the balance the first one left. The row under the key must be the same
    charge, or the spend raises ``ValueError`` (`_balance_left_by`).

    Returns:
        The remaining balance.

    Raises:
        InsufficientBalanceError: If the org doesn't have enough credits.
    """
    if not settings.config.enable_credit:
        return await DisabledUserCredit().spend_credits()
    # Personal-org delegation runs BEFORE the amount checks — the user
    # ledger handles refunds/zero natively, and guarding first would drop
    # reconciliation refunds for every personal-org (i.e. ordinary) user.
    owner_id = await _personal_org_owner(org_id)
    if owner_id is not None:
        # The owner's wallet pays for the owner's own spend and nobody else's.
        if user_id != owner_id:
            raise InsufficientBalanceError(
                "A personal organization pays only for its owner's usage",
                user_id=user_id,
                balance=0,
                amount=amount,
            )
        credit_model = await get_user_credit_model(owner_id)
        return await credit_model.spend_credits(
            user_id=owner_id,
            cost=amount,
            metadata=UsageTransactionMetadata.model_validate(metadata or {}),
            fail_insufficient_credits=fail_insufficient_credits,
            transaction_key=transaction_key,
        )

    if amount == 0:
        return await get_org_credits(org_id)

    duplicate: DataError | None = None
    try:
        result = await prisma.query_raw(
            # Only a spend that must not overdraw is guarded; a refund
            # (amount < 0) or a debt-permitted spend always lands, creating the
            # balance row if needed.
            _GUARDED_SPEND if amount > 0 and fail_insufficient_credits else _SPEND,
            amount,
            org_id,
            transaction_key,
            user_id,
            team_id,
            dumps(SafeJson(metadata).data) if metadata else None,
        )
    except DataError as error:
        if transaction_key is None or sqlstate(error) != UNIQUE_VIOLATION:
            raise
        result, duplicate = [], error
    if result:
        return result[0]["balance"]

    spent = await _balance_left_by(
        org_id, transaction_key, user_id=user_id, team_id=team_id, amount=amount
    )
    if spent is not None:
        # An earlier send of this spend made it, and its answer was lost.
        return spent
    if duplicate is not None:
        raise duplicate
    # No row matched — insufficient balance
    current = await get_org_credits(org_id)
    raise InsufficientBalanceError(
        f"Organization has {current} credits but needs {amount}",
        user_id=user_id,
        balance=current,
        amount=amount,
    )


# The balance change and its ledger row, in one statement: $1 the amount
# spent, $2 the org, $3 the transaction key (None for a fresh one), $4 who
# spent, $5 the team (none for an empty one, as a team-less spend records),
# $6 the metadata as JSON. Each returns the balance left, or no row when the
# guarded debit's balance can't cover it.
_RECORD = """
    INSERT INTO "OrgCreditTransaction" (
        "transactionKey", "orgId", "initiatedByUserId", "teamId", "amount",
        "type", "runningBalance", "metadata"
    )
    SELECT
        COALESCE($3::text, gen_random_uuid()::text), $2::text, $4::text,
        NULLIF($5::text, ''),
        -$1::int, 'USAGE'::"CreditTransactionType", changed."balance",
        $6::jsonb
    FROM changed
    RETURNING "runningBalance" AS "balance"
"""
_GUARDED_SPEND = (
    """
    WITH changed AS (
        UPDATE "OrgBalance"
        SET "balance" = "balance" - $1, "updatedAt" = NOW()
        WHERE "orgId" = $2 AND "balance" >= $1
        RETURNING "balance"
    )
    """
    + _RECORD
)
_SPEND = (
    """
    WITH changed AS (
        INSERT INTO "OrgBalance" ("orgId", "balance", "updatedAt")
        VALUES ($2, -$1::int, NOW())
        ON CONFLICT ("orgId")
        DO UPDATE SET "balance" = "OrgBalance"."balance" - $1,
                      "updatedAt" = NOW()
        RETURNING "balance"
    )
    """
    + _RECORD
)


async def _balance_left_by(
    org_id: str,
    transaction_key: str | None,
    *,
    user_id: str,
    team_id: str | None,
    amount: int,
) -> int | None:
    """The balance the org spend keyed *transaction_key* left, when the ledger
    has it; None when it doesn't, or for no key.

    Raises:
        ValueError: the ledger's row under the key is another charge: a resend
            must match the charge it repeats (its member, its team and its
            amount), so this one is neither answered as made nor made.
    """
    if transaction_key is None:
        return None
    spent = await prisma.orgcredittransaction.find_unique(
        where={
            "orgCreditTransactionIdentifier": {
                "transactionKey": transaction_key,
                "orgId": org_id,
            }
        }
    )
    if spent is None:
        return None
    if not (
        repeats_the_charge(spent, amount)
        and spent.initiatedByUserId == user_id
        and spent.teamId == (team_id or None)
    ):
        raise ValueError(
            f"Spend key {transaction_key} already names another charge on org "
            f"{org_id}'s ledger"
        )
    if spent.runningBalance is None:
        # Defensive: the statement that writes a keyed spend's row records
        # its balance, so none is expected without one.
        return await get_org_credits(org_id)
    return spent.runningBalance


async def top_up_org_credits(
    org_id: str,
    amount: int,
    user_id: str | None = None,
    metadata: dict | None = None,
) -> int:
    """Atomically add credits to the org balance.

    Creates the OrgBalance row if it doesn't exist (upsert pattern via raw SQL).

    Personal orgs credit the owner's user wallet instead, keeping the
    single-ledger invariant established by :func:`spend_org_credits`.

    Returns the new balance.
    """
    if amount <= 0:
        raise ValueError("Top-up amount must be positive")

    owner_id = await _personal_org_owner(org_id)
    if owner_id is not None:
        credit_model = await get_user_credit_model(owner_id)
        reason = (metadata or {}).get("reason", "Org credit top-up")
        return await credit_model.grant_credits(
            user_id=owner_id, amount=amount, reason=reason
        )

    # Atomic upsert — INSERT or UPDATE in one statement.
    # Uses RETURNING to get the new balance in the same statement,
    # avoiding a stale read from a separate query.
    result = await prisma.query_raw(
        """
        INSERT INTO "OrgBalance" ("orgId", "balance", "updatedAt")
        VALUES ($1, $2, NOW())
        ON CONFLICT ("orgId")
        DO UPDATE SET "balance" = "OrgBalance"."balance" + $2, "updatedAt" = NOW()
        RETURNING "balance"
        """,
        org_id,
        amount,
    )

    new_balance = result[0]["balance"]

    # Record the transaction
    tx_data: dict = {
        "orgId": org_id,
        "amount": amount,
        "type": CreditTransactionType.TOP_UP,
        "runningBalance": new_balance,
    }
    if user_id:
        tx_data["initiatedByUserId"] = user_id
    if metadata:
        tx_data["metadata"] = SafeJson(metadata)

    await prisma.orgcredittransaction.create(data=tx_data)

    return new_balance


async def get_org_transaction_history(
    org_id: str,
    limit: int = 50,
    offset: int = 0,
    time_ceiling: datetime | None = None,
    transaction_type: str | None = None,
) -> list[dict]:
    """Get credit transaction history for an organization."""
    where: OrgCreditTransactionWhereInput = {
        "orgId": org_id,
        "isActive": True,
    }
    if time_ceiling:
        where["createdAt"] = {"lt": time_ceiling}
    if transaction_type:
        where["type"] = CreditTransactionType(transaction_type)

    transactions = await prisma.orgcredittransaction.find_many(
        where=where,
        order={"createdAt": "desc"},
        take=limit,
        skip=offset,
    )
    return [
        {
            "transactionKey": t.transactionKey,
            "createdAt": t.createdAt,
            "amount": t.amount,
            "type": t.type,
            "runningBalance": t.runningBalance,
            "initiatedByUserId": t.initiatedByUserId,
            "teamId": t.teamId,
            "metadata": t.metadata,
        }
        for t in transactions
    ]


async def get_seat_info(org_id: str) -> dict:
    """Get seat utilization for an organization."""
    seats = await prisma.organizationseatassignment.find_many(
        where={"organizationId": org_id}
    )
    total = len(seats)
    active = sum(1 for s in seats if s.status == "ACTIVE")
    return {
        "total": total,
        "active": active,
        "inactive": total - active,
        "seats": [
            {
                "userId": s.userId,
                "seatType": s.seatType,
                "status": s.status,
                "createdAt": s.createdAt,
            }
            for s in seats
        ],
    }


async def assign_seat(
    org_id: str,
    user_id: str,
    seat_type: str = "FREE",
    assigned_by: str | None = None,
) -> dict:
    """Assign a seat to a user in the organization."""
    seat = await prisma.organizationseatassignment.upsert(
        where={
            "organizationId_userId": {
                "organizationId": org_id,
                "userId": user_id,
            }
        },
        data={
            "create": {
                "organizationId": org_id,
                "userId": user_id,
                "seatType": seat_type,
                "status": "ACTIVE",
                "assignedByUserId": assigned_by,
            },
            "update": {
                "seatType": seat_type,
                "status": "ACTIVE",
                "assignedByUserId": assigned_by,
            },
        },
    )
    return {
        "userId": seat.userId,
        "seatType": seat.seatType,
        "status": seat.status,
    }


async def unassign_seat(org_id: str, user_id: str) -> None:
    """Deactivate a user's seat assignment."""
    await prisma.organizationseatassignment.update(
        where={
            "organizationId_userId": {
                "organizationId": org_id,
                "userId": user_id,
            }
        },
        data={"status": "INACTIVE"},
    )


class OrgCreditModel(UserCreditBase):
    """Credit model that routes billing operations to the org-level tables.

    Wraps the standalone org credit functions so that billing routes can
    transparently operate on org credits when an ``organization_id`` is
    present in the request context.
    """

    def __init__(self, org_id: str):
        self._org_id = org_id

    async def get_credits(
        self, user_id: str, organization_id: str | None = None
    ) -> int:
        return await get_org_credits(self._org_id)

    async def get_transaction_history(
        self,
        user_id: str,
        transaction_count_limit: int,
        transaction_time_ceiling: datetime | None = None,
        transaction_type: str | None = None,
        cursor: str | None = None,
        viewer_organization_id: str | None = None,
        spend_view: SpendView | None = None,
        charges: ChargeFilter = EVERY_CHARGE,
    ) -> TransactionHistory:
        return await get_credit_history(
            user_id=user_id,
            organization_id=self._org_id,
            transaction_count_limit=transaction_count_limit,
            transaction_time_ceiling=transaction_time_ceiling,
            transaction_type=transaction_type,
            cursor=cursor,
            viewer_organization_id=viewer_organization_id,
            spend_view=spend_view,
            charges=charges,
        )

    async def get_refund_requests(self, user_id: str) -> list[RefundRequest]:
        return []

    async def spend_credits(
        self,
        user_id: str,
        cost: int,
        metadata: UsageTransactionMetadata,
        fail_insufficient_credits: bool = True,
        transaction_key: str | None = None,
    ) -> int:
        return await spend_org_credits(
            self._org_id,
            user_id,
            cost,
            metadata=metadata.model_dump(),
            fail_insufficient_credits=fail_insufficient_credits,
            transaction_key=transaction_key,
        )

    async def top_up_credits(
        self,
        user_id: str,
        amount: int,
        organization_id: str | None = None,
        **kwargs,
    ):
        # Org-level billing has no payment path yet. Until top_up_intent and
        # fulfill_checkout exist, no caller may add to the org balance here;
        # promotional grants go through grant_credits explicitly.
        raise NotImplementedError("Org-level Stripe top-up not yet implemented")

    async def grant_credits(
        self,
        user_id: str,
        amount: int,
        reason: str,
        transaction_key: str | None = None,
    ) -> int:
        return await top_up_org_credits(
            self._org_id, amount, user_id=user_id, metadata={"reason": reason}
        )

    async def onboarding_reward(
        self, user_id: str, credits: int, step: OnboardingStep
    ) -> bool:
        return False

    async def top_up_intent(
        self,
        user_id: str,
        amount: int,
        datafast_visitor_id: str | None = None,
        datafast_session_id: str | None = None,
    ) -> str:
        raise NotImplementedError("Org-level Stripe top-up intent not yet implemented")

    async def top_up_refund(
        self, user_id: str, transaction_key: str, metadata: dict[str, str]
    ) -> int:
        raise NotImplementedError("Org-level top-up refund not yet implemented")

    async def deduct_credits(self, request: stripe.Refund | stripe.Dispute):
        raise NotImplementedError("Org-level credit deduction not yet implemented")

    async def handle_dispute(self, dispute: stripe.Dispute):
        raise NotImplementedError("Org-level dispute handling not yet implemented")

    async def fulfill_checkout(
        self, *, session_id: str | None = None, user_id: str | None = None
    ):
        raise NotImplementedError("Org-level checkout fulfillment not yet implemented")

    async def list_invoices(
        self, user_id: str, limit: int = 24
    ) -> list[InvoiceListItem]:
        org = await prisma.organization.find_unique(where={"id": self._org_id})
        if not org or not org.stripeCustomerId:
            return []

        limit = max(1, min(limit, 100))
        try:
            invoices = await stripe_call(
                stripe.Invoice.list_async,
                customer=org.stripeCustomerId,
                limit=limit,
            )
        except stripe.StripeError:
            logger.exception("Stripe invoice list failed for org %s", self._org_id)
            return []

        return [
            InvoiceListItem(
                id=invoice.id or "",
                number=invoice.number,
                created_at=datetime.fromtimestamp(
                    invoice.created or 0,
                    tz=timezone.utc,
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
