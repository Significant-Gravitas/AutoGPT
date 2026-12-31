import { type CheckedAccount, getOwned } from "./checkAddress";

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
  return hasPlace || getOwned(buyer).length > 0
    ? "may-be-now"
    : "waits-for-theirs";
}

/** Why nothing is given to an account, or null. */
export function describeBlocked({ user }: CheckedAccount) {
  if (user.banned) {
    return "This account is banned, so nothing is given while it is.";
  }
  return user.isClosed
    ? "The owner of this account asked to delete it, so nothing is given while it is closed."
    : null;
}
