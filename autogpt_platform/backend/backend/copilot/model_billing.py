"""Recover platform-funded generations without replaying chat or sending a new request."""

from backend.blocks.model_catalog.blocks import (
    FalModelCatalogBlock,
    ReplicateModelCatalogBlock,
)
from backend.blocks.model_catalog.providers import Catalog
from backend.blocks.model_catalog.reservations import Reservation, recover_reservations
from backend.blocks.model_catalog.settlement import Receipt, reconcile_jobs
from backend.data.credit import UsageTransactionMetadata, model_refund_key
from backend.data.db_accessors import credit_db
from backend.data.expert_spend import refund_expert_spend
from backend.integrations.credentials_store import (
    fal_credentials,
    replicate_credentials,
)
from backend.util.settings import Settings


async def refund_model_run(receipt: Receipt | Reservation, amount: int) -> None:
    block = (
        FalModelCatalogBlock()
        if receipt.provider == "fal"
        else ReplicateModelCatalogBlock()
    )
    await credit_db().spend_credits(
        user_id=receipt.user_id,
        cost=-amount,
        metadata=UsageTransactionMetadata(
            chat_session_id=receipt.session_id,
            node_exec_id=receipt.node_exec_id,
            block_id=block.id,
            block=block.name,
            reservation_action=(
                "recover" if isinstance(receipt, Reservation) else "refund"
            ),
            reason=(
                "copilot_model_recovery"
                if isinstance(receipt, Reservation)
                else "copilot_model_refund"
            ),
        ),
    )
    if receipt.spend_buckets and Settings().config.enable_credit:
        await refund_expert_spend(
            receipt.spend_buckets,
            amount,
            refund_key=model_refund_key(
                receipt.user_id, receipt.session_id, receipt.node_exec_id
            ),
        )


async def settle_pending_runs() -> None:
    await recover_reservations(refund_model_run)
    await reconcile_jobs(
        {
            "fal": Catalog("fal", fal_credentials.api_key),
            "replicate": Catalog("replicate", replicate_credentials.api_key),
        },
        refund_model_run,
    )
