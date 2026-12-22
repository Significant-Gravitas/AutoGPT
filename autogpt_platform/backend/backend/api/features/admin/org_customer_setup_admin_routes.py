"""Admin endpoints that set up a customer in one step: organization access, a
plan, seats and credits, saved under the buyer's email before or after they
sign up."""

from autogpt_libs.auth import User, requires_admin_user
from fastapi import APIRouter, Security

from backend.api.features.orgs.customer_setup_admin import (
    CustomerSetupResult,
    NewCustomerSetup,
    PendingCustomerSetup,
    cancel_setup,
    change_setup,
    list_setups,
    set_up_customer,
)
from backend.data.org_customer_setup import CustomerSetupTerms

router = APIRouter(
    prefix="/admin/org-customer-setups",
    tags=["admin"],
    dependencies=[Security(requires_admin_user)],
)
# The writes record the admin the token is for (``admin.user_id``), never the
# account an admin acts as with X-Act-As-User-Id.


@router.get("", summary="List waiting customer setups")
async def get_customer_setups() -> list[PendingCustomerSetup]:
    """The setups not applied yet, newest first, with what each waits for.
    Admin-only."""
    return await list_setups()


@router.post("", summary="Set up a customer")
async def post_customer_setup(
    request: NewCustomerSetup,
    admin: User = Security(requires_admin_user),
) -> CustomerSetupResult:
    """Give the buyer with this email organization access, a plan, seats and
    credits together. It applies at once to an account that has proved the
    address, and otherwise waits for one. Admin-only."""
    return await set_up_customer(admin.user_id, request)


@router.put("/{setup_id}", summary="Change a waiting customer setup")
async def put_customer_setup(
    setup_id: str,
    request: CustomerSetupTerms,
    admin: User = Security(requires_admin_user),
) -> CustomerSetupResult:
    """Replace everything but the email of a setup that isn't applied yet.
    Admin-only."""
    return await change_setup(setup_id, admin.user_id, request)


@router.delete(
    "/{setup_id}", summary="Cancel a waiting customer setup", status_code=204
)
async def delete_customer_setup(
    setup_id: str,
    admin: User = Security(requires_admin_user),
) -> None:
    """Remove a setup that isn't applied yet, and the organization access it
    gave. Admin-only."""
    await cancel_setup(setup_id, admin.user_id)
