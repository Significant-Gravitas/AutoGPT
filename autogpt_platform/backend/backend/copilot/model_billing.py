"""Recover platform-funded generations without replaying chat or sending a new request."""

from datetime import datetime, timezone

from backend.blocks.model_catalog.blocks import (
    FalModelCatalogBlock,
    ReplicateModelCatalogBlock,
)
from backend.blocks.model_catalog.jobs import Receipt, reconcile_jobs
from backend.blocks.model_catalog.providers import Catalog
from backend.data.credit import UsageTransactionMetadata, model_refund_key
from backend.data.db_accessors import credit_db
from backend.data.expert_spend import refund_expert_spend
from backend.integrations.credentials_store import (
    fal_credentials,
    replicate_credentials,
)
from backend.util.settings import Settings


async def refund_model_run(receipt: Receipt, amount: int) -> None:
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
            reason="copilot_model_refund",
        ),
    )
    if receipt.expert_id and Settings().config.enable_credit:
        await refund_expert_spend(
            receipt.expert_id,
            amount,
            refund_key=model_refund_key(
                receipt.user_id, receipt.session_id, receipt.node_exec_id
            ),
            charged_at=datetime.fromtimestamp(receipt.submitted_at, tz=timezone.utc),
        )


async def settle_pending_runs() -> None:
    await reconcile_jobs(
        {
            "fal": Catalog("fal", fal_credentials.api_key),
            "replicate": Catalog("replicate", replicate_credentials.api_key),
        },
        refund_model_run,
    )
