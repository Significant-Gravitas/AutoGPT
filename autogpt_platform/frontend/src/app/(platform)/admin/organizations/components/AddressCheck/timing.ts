import {
  type CheckedAccount,
  getOwned,
  getOwnedWithoutPlan,
} from "./checkAddress";

/** Whose a setup is: the account the check found, "asked" for one that only
 * the server's question names, or nobody's yet. */
export type Buyer = CheckedAccount | "asked" | null;

export type Timing =
  | "no-account"
  | "asked"
  | "banned"
  | "closed"
  | "not-proved"
  | "waits-for-theirs"
  /** All of theirs have a plan, so the server wants a name for this one. */
  | "needs-a-name"
  | "may-be-now";

/** When the server gives a setup, as far as this page can know. *hasPlace*
 * when it names an organization, new or theirs. There is no "now": who created
 * an organization, whether it is archived and whether the server asks first
 * decide it there, and aren't said here. */
export function getTiming(buyer: Buyer, hasPlace: boolean): Timing {
  if (!buyer) return "no-account";
  if (buyer === "asked") return "asked";
  if (buyer.user.banned) return "banned";
  if (buyer.user.isClosed) return "closed";
  if (!buyer.user.emailVerified) return "not-proved";
  if (hasPlace || getOwnedWithoutPlan(buyer).length > 0) return "may-be-now";
  return getOwned(buyer).length > 0 ? "needs-a-name" : "waits-for-theirs";
}

export const BLOCKED = {
  banned: "This account is banned, so nothing is given while it is.",
  closed:
    "The owner of this account asked to delete it, so nothing is given while it is closed.",
};

/** Why nothing is given to an account, or null. */
export function describeBlocked({ user }: CheckedAccount) {
  if (user.banned) return BLOCKED.banned;
  return user.isClosed ? BLOCKED.closed : null;
}
