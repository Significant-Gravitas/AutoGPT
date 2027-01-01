"""Which customer setups are an account's own, for every query that asks."""

from backend.data.proven_email import select_proven_emails

# How the audit log names what happens to a setup: `org_customer_setup.audit` writes it,
# and whoever asks whether one was put on an organization reads it.
SETUP_ACTIONS = "org_customer_setup"
APPLY = "apply"
SETUP_APPLIED = f"{SETUP_ACTIONS}.{APPLY}"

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

# One nobody claimed, saved under the address account $1 signs in with but has
# not proved, which is none of the account's (yet).
IS_SETUP_FOR_UNPROVED_ADDRESS = f"""(
    "claimedByUserId" IS NULL
    AND "email" IN (
        SELECT lower(sign_in."email")
        FROM {{schema_prefix}}"UserAuthIdentity" sign_in
        WHERE sign_in."id" = $1
    )
    AND {IS_SETUP_OF_ACCOUNT} IS NOT TRUE
)"""
