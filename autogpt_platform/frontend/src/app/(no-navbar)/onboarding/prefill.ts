import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { ExperimentAssignment } from "@/app/api/__generated__/models/experimentAssignment";
import type { FrontendFlagValues } from "@/app/api/__generated__/models/frontendFlagValues";
import type { PlatformConfig } from "@/app/api/__generated__/models/platformConfig";
import type { SubscriptionStatusResponse } from "@/app/api/__generated__/models/subscriptionStatusResponse";
import type { UserOnboarding } from "@/app/api/__generated__/models/userOnboarding";

/**
 * What the server read for the wizard's first render, for one account. Each
 * read is left out when it failed, answered other than 200, or missed the
 * deadline; the browser then asks for it itself, as it always did.
 */
export interface OnboardingPrefill {
  userID: string;
  /** When the server read it (ms since the epoch), so the cache ages it. */
  readAt: number;
  platformConfig?: PlatformConfig;
  featureFlags?: FrontendFlagValues;
  /** Only when the interview flag is on, the one case the browser asks too. */
  interviewAssignment?: { assignment: ExperimentAssignment | null };
  signInProviders?: string[];
  signInConnection?: {
    provider: string;
    credentials: CredentialsMetaResponse[];
  };
  subscription?: SubscriptionStatusResponse;
  onboardingState?: UserOnboarding;
}
