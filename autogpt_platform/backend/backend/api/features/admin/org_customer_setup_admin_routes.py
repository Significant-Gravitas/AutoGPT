"""Admin endpoints that set up a customer in one step: organization access, a
plan, seats and credits, saved under the buyer's email before or after they
sign up."""

import logging

from autogpt_libs.auth import User, requires_admin_user
from fastapi import APIRouter, Query, Security

from backend.api.features.orgs.customer_setup_address import (
    AddressToCheck,
    CheckedAddress,
    check_address,
)
from backend.api.features.orgs.customer_setup_admin import (
    CustomerSetupResult,
    NewCustomerSetup,
    PendingCustomerSetupPage,
    cancel_setup,
    change_setup,
    list_setups,
    set_up_customer,
)
from backend.api.features.orgs.customer_setup_destination import ChangedCustomerSetup
from backend.api.features.orgs.customer_setup_move import MovedCustomerSetup, move_setup
from backend.data.setup_refusals import refused_with
from backend.util.models import MAX_PAGE

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/org-customer-setups",
    tags=["admin"],
    dependencies=[Security(requires_admin_user)],
)
# The writes record the admin the token is for (``admin.user_id``), never the
# account an admin acts as with X-Act-As-User-Id.


@router.get("", summary="List waiting customer setups")
async def get_customer_setups(
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
    page_size: int = Query(default=25, ge=1, le=50),
) -> PendingCustomerSetupPage:
    """The setups not applied yet, newest first, with what each waits for.
    No search by email, which would put it in the URL and so in access logs.
    Admin-only."""
    return await list_setups(page, page_size)


@router.post("", summary="Set up a customer", responses=refused_with(400, 409))
async def post_customer_setup(
    request: NewCustomerSetup,
    admin: User = Security(requires_admin_user),
) -> CustomerSetupResult:
    """Give the buyer with this email organization access, a plan, seats and
    credits together. It applies at once to an account that has proved the
    address, and otherwise waits for one. When the email belongs to an account the
    request doesn't confirm, or the account created team organizations without a
    plan and the request doesn't say it is for one of them, nothing is saved and
    the answer is what to confirm or choose. Admin-only."""
    return await set_up_customer(admin.user_id, request)


@router.post(
    "/check-address",
    summary="Check a customer's address",
    responses=refused_with(409),
)
async def post_address_to_check(
    request: AddressToCheck,
    admin: User = Security(requires_admin_user),
) -> CheckedAddress:
    """The account that signs in with an address, how it signs in, whether it can take
    a setup, and its organizations. Saves nothing. Admin-only."""
    # Never the address.
    logger.info(f"Admin user {admin.user_id} is checking a customer's address")
    return await check_address(request.email)


@router.put(
    "/{setup_id}",
    summary="Change a waiting customer setup",
    responses=refused_with(400, 404, 409),
)
async def put_customer_setup(
    setup_id: str,
    request: ChangedCustomerSetup,
    admin: User = Security(requires_admin_user),
) -> CustomerSetupResult:
    """Replace everything but the email of a setup that isn't applied yet. Asks
    about its account and its organization as setting one up does. Admin-only."""
    return await change_setup(setup_id, admin.user_id, request)


@router.post(
    "/{setup_id}/move",
    summary="Move a waiting customer setup",
    responses=refused_with(400, 404, 409),
)
async def move_customer_setup(
    setup_id: str,
    request: MovedCustomerSetup,
    admin: User = Security(requires_admin_user),
) -> CustomerSetupResult:
    """Give a setup that isn't applied yet to another address, with what was sold.
    Asks about the account there as setting one up does, with nothing changed until
    it is answered, and takes back the organization access it gave before.
    Admin-only."""
    return await move_setup(setup_id, admin.user_id, request)


@router.delete(
    "/{setup_id}",
    summary="Cancel a waiting customer setup",
    status_code=204,
    responses=refused_with(404, 409),
)
async def delete_customer_setup(
    setup_id: str,
    admin: User = Security(requires_admin_user),
) -> None:
    """Remove a setup that isn't applied yet, and the organization access it
    gave. Admin-only."""
    await cancel_setup(setup_id, admin.user_id)
