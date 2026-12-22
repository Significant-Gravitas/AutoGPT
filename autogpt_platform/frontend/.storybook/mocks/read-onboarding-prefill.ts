/** Storybook stand-in for onboarding's `server/readOnboardingPrefill`: the real
 *  one lists sign-in accounts through the database client. Stories render
 *  signed out, so the layout never calls it. */
import type { OnboardingPrefill } from "../../src/app/(no-navbar)/onboarding/prefill";

export async function readOnboardingPrefill(
  userID: string,
): Promise<OnboardingPrefill> {
  return { userID, readAt: Date.now() };
}
