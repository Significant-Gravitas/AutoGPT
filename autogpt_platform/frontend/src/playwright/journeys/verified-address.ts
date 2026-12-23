import { expect, type Page } from "@playwright/test";
import { emailLink, waitForEmails } from "./fake-postmark";
import {
  authHeaders,
  finishAccountSetup,
  type JourneyUser,
  signIn,
} from "./journey-user";

// The subject is backend/notifications/auth.py's; the link is Better Auth's,
// /api/auth/verify-email?token=…
const VERIFY_SUBJECT = "Verify your AutoGPT Platform email";
const VERIFY_LINK = /\/api\/auth\/verify-email\?/;

/** Asks for the verification email a signed-in user can, and opens its link,
 * read from the stack's fake Postmark (`requireCapturedEmail`). */
export async function verifyAddress(page: Page, email: string) {
  const response = await page.request.post(
    "/api/auth/send-verification-email",
    { headers: authHeaders(), data: { email, callbackURL: "/home" } },
  );
  expect(
    response.ok(),
    `asking for a verification email: ${response.status()}`,
  ).toBe(true);
  const [message] = await waitForEmails(email, 1, {
    matching: (sent) => sent.subject === VERIFY_SUBJECT,
  });
  await page.goto(emailLink(message, VERIFY_LINK));
  await expect(page).toHaveURL(/\/home$/);
  expect(
    await isEmailVerified(page),
    "the address once its verification link is opened",
  ).toBe(true);
}

/** Proves `user`'s address as a person does, by its emailed link, then signs
 * in again, as that link's own sign-in does where the stack requires
 * verification: a sign-in has the backend read the address afresh, as it
 * keeps what it read for minutes. */
export async function proveAddress(page: Page, user: JourneyUser) {
  await verifyAddress(page, user.email);
  await signIn(page, user);
  await finishAccountSetup(page);
}

/** Whether the signed-in user has verified their address, read past the
 * session cookie cache, which keeps the user as they signed in. */
export async function isEmailVerified(page: Page) {
  const response = await page.request.get("/api/auth/get-session", {
    params: { disableCookieCache: "true" },
  });
  expect(response.ok(), `reading the session: ${response.status()}`).toBe(true);
  const session = (await response.json()) as {
    user?: { emailVerified?: boolean };
  } | null;
  return session?.user?.emailVerified;
}
