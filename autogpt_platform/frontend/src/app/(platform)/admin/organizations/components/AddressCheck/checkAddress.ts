import {
  getAdminListAnAccountSTeamOrganizations,
  postAdminCheckACustomerSAddress,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { okData } from "@/app/api/helpers";
import type { AdminUser } from "../../../users/helpers";

/** *email* is the address that was checked, in lowercase: the account's own
 * may have capitals. */
type CheckedUser = Pick<
  AdminUser,
  "id" | "email" | "name" | "image" | "createdAt" | "emailVerified" | "banned"
> & {
  /** Its owner asked to delete it. */
  isClosed: boolean;
};

export interface CheckedAccount {
  user: CheckedUser;
  organizations: OrgPlanSummary[];
}

/** Who signs in with *address*, or null when nobody does. */
export async function findUser(address: string): Promise<CheckedUser | null> {
  const email = normalizeAddress(address);
  const answer = okData(await postAdminCheckACustomerSAddress({ email }));
  if (!answer) throw new Error("The address wasn't checked");
  const { account } = answer;
  if (!account) return null;
  return {
    id: account.id,
    email,
    name: account.name ?? "",
    image: null,
    createdAt: new Date(account.created_at),
    emailVerified: account.is_verified,
    banned: account.is_banned,
    isClosed: account.is_closed,
  };
}

/** The account that signs in with *address*, or null when none does. */
export async function checkAddress(
  address: string,
): Promise<CheckedAccount | null> {
  const user = await findUser(address);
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
