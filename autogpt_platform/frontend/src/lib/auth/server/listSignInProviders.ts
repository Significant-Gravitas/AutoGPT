import { auth } from "@/lib/auth/auth";

/**
 * The providers the signed-in account signs in with, by name only, in the
 * order Better Auth lists its accounts. `/api/auth/sign-in-providers` answers
 * the browser with it, and the onboarding layout reads it for the first render.
 */
export async function listSignInProviders(headers: Headers): Promise<string[]> {
  const accounts = await auth.api.listUserAccounts({ headers });
  return Array.from(new Set(accounts.map((account) => account.providerId)));
}
