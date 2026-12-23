import { decodeJwt } from "jose";

/** Where someone signed in lands when the emailed link they open is for
 *  another account. Their session stays as it is. */
export const OTHER_ACCOUNT_PATH = "/auth/other-account";

/** Whether a verification link belongs to an account other than the one signed
 *  in. The signature isn't checked: the endpoint does that, this only compares.
 *  By account id first, because a used change-of-email link names an address
 *  its own account no longer has. */
export function isLinkForAnotherAccount(
  token: unknown,
  session: { user: { id: string; email: string } } | null,
) {
  if (!session || typeof token !== "string") return false;
  const link = readLink(token);
  if (typeof link?.userId === "string") return link.userId !== session.user.id;
  if (typeof link?.email !== "string") return false;
  return link.email.toLowerCase() !== session.user.email.toLowerCase();
}

function readLink(token: string) {
  try {
    return decodeJwt<{ userId?: unknown; email?: unknown }>(token);
  } catch {
    return null;
  }
}
