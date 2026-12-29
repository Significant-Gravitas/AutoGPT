import { verifyJWT } from "better-auth/crypto";

/** Where someone signed in lands when the emailed link they open is for
 *  another account. Their session stays as it is. */
export const OTHER_ACCOUNT_PATH = "/auth/other-account";

interface VerificationLink {
  userId?: unknown;
  email?: unknown;
}

/** What a verification link says, or null for one that is expired or isn't
 *  ours. Better Auth answers those itself, and changes no session. */
export async function readVerificationLink(
  token: unknown,
  secret: string,
): Promise<VerificationLink | null> {
  if (typeof token !== "string") return null;
  return verifyJWT(token, secret);
}

/** Whether a link belongs to an account other than the one signed in. By
 *  account id first, because a used change-of-email link names an address its
 *  own account no longer has. */
export function isLinkForAnotherAccount(
  link: VerificationLink,
  session: { user: { id: string; email: string } } | null,
) {
  if (!session) return false;
  if (typeof link.userId === "string") return link.userId !== session.user.id;
  if (typeof link.email !== "string") return false;
  return link.email.toLowerCase() !== session.user.email.toLowerCase();
}
