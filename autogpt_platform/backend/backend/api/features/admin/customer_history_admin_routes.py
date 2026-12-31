"""Admin endpoints for what was done for one customer."""

import logging

from autogpt_libs.auth import User, requires_admin_user
from fastapi import APIRouter, Security

from backend.data.customer_history import (
    CustomerHistory,
    history_of_organization,
    history_of_setup,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/customer-history",
    tags=["admin"],
    dependencies=[Security(requires_admin_user)],
)


@router.get("/orgs/{org_id}", summary="Get a team organization's history")
async def get_history_of_organization(
    org_id: str, admin: User = Security(requires_admin_user)
) -> CustomerHistory:
    """Its plan, credits and access, and the setups it was given: who changed what,
    and when, newest first. Admin-only."""
    logger.info(f"Admin user {admin.user_id} reads the history of org {org_id}")
    return await history_of_organization(org_id)


@router.get("/setups/{setup_id}", summary="Get a customer setup's history")
async def get_history_of_setup(
    setup_id: str, admin: User = Security(requires_admin_user)
) -> CustomerHistory:
    """The same of one customer's setup, waiting or not. Admin-only."""
    logger.info(f"Admin user {admin.user_id} reads the history of setup {setup_id}")
    return await history_of_setup(setup_id)
