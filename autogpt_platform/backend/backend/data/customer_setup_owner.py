"""Which customer setups are an account's own, for every query that asks."""

from backend.data.proven_email import select_proven_emails

# A condition on "OrgCustomerSetup": one account $1 claimed, whatever its
# address is now and whether it is still proved, or one nobody claimed that was
# saved under the address it proved. A sign-in takes these
# (``org_customer_setup``), turning the account's organizations off stops them
# (``org_access``) and its erasure deletes them (``account_erasure/database``).
IS_SETUP_OF_ACCOUNT = f"""(
    "claimedByUserId" = $1
    OR ("claimedByUserId" IS NULL AND "email" IN (
        SELECT proven.email
        FROM ({select_proven_emails('account."id" = $1')}) proven
    ))
)"""
