import { getAdminListAnAccountSTeamOrganizations } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { okData } from "@/app/api/helpers";
import type { AdminUser } from "../../../users/helpers";
import { lookUpUser } from "../../../users/useAdminUserLookup";

export interface CheckedAccount {
  user: AdminUser;
  organizations: OrgPlanSummary[];
}

/** The account that signs in with *address*, or null when none does. */
export async function checkAddress(
  address: string,
): Promise<CheckedAccount | null> {
  const user = await lookUpUser({
    kind: "email",
    value: normalizeAddress(address),
  });
  if (!user) return null;
  const organizations = okData(
    await getAdminListAnAccountSTeamOrganizations({ user_id: user.id }),
  );
  if (!organizations)
    throw new Error("The account's organizations didn't load");
  return { user, organizations };
}

export function normalizeAddress(address: string) {
  return address.trim().toLowerCase();
}

export function getOwned({ user, organizations }: CheckedAccount) {
  return organizations.filter((org) => org.owner_user_id === user.id);
}

/** Theirs that a setup can go on. */
export function getOwnedWithoutPlan(account: CheckedAccount) {
  return getOwned(account).filter((org) => org.plan === null);
}
