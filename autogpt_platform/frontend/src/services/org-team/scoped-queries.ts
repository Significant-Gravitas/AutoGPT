import {
  getGetV1GetNotificationPreferencesQueryKey,
  getGetV1GetUserTimezoneQueryKey,
} from "@/app/api/__generated__/endpoints/auth/auth";
import { getGetSubscriptionStatusQueryKey } from "@/app/api/__generated__/endpoints/credits/credits";
import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { getGetV1ListProvidersQueryKey } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { getGetV2ListPendingInvitationsForCurrentUserQueryKey } from "@/app/api/__generated__/endpoints/invitations/invitations";
import { getGetV1OnboardingStateQueryKey } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetPlatformConfigQueryKey } from "@/app/api/__generated__/endpoints/platform-config/platform-config";
import {
  getGetV2GetUserProfileQueryKey,
  getGetV2ListStoreAgentsQueryKey,
} from "@/app/api/__generated__/endpoints/store/store";
import { getGetTrialsGetTrialStatusQueryKey } from "@/app/api/__generated__/endpoints/trials/trials";
import { getQueryClient } from "@/lib/react-query/queryClient";
import {
  type FlagsResponse,
  readFlag,
} from "@/services/feature-flags/last-answer";
import { Flag } from "@/services/feature-flags/use-get-flag";

const FLAG_QUERIES = { queryKey: getGetFeatureFlagsQueryKey() };
const FLAGS_MAX_WAIT_MS = 5_000;

/**
 * Refetches everything loaded so far, flags aside. resetQueries, not clear():
 * clear() leaves mounted observers pending for good. Flags belong to the
 * account, not to an organization: with them dropped, nothing says whether
 * organizations are on, and OrgTeamProvider would start over.
 */
export function resetScopedQueries() {
  void getQueryClient().resetQueries({
    predicate: (query) => query.queryKey[0] !== FLAG_QUERIES.queryKey[0],
  });
}

/**
 * `resetScopedQueries` for the first organization a page load opens, which
 * somebody may be typing through: what is the same in every organization stays,
 * loaded or on its way, so the parts of the page that show it aren't rebuilt and
 * it isn't asked for twice. What failed is asked for again.
 */
export function resetQueriesForFirstOrganization() {
  const same = pathsSameInEveryOrganization();
  void getQueryClient().resetQueries({
    predicate: ({ queryKey: [path, ...rest], state }) => {
      if (path === FLAG_QUERIES.queryKey[0]) return false;
      const stays =
        state.status !== "error" &&
        same.has(path) &&
        !rest.some(namesOrganization);
      return !stays;
    },
  });
}

/**
 * Where answers come from that are the same whichever organization is open.
 * Add one only after reading its route on the server: it may take neither an
 * organization nor a team.
 *
 * Read when needed, not as this file loads: much of the app loads it, also
 * tests that stand in for a generated file with only the part they use.
 */
function pathsSameInEveryOrganization() {
  return new Set<unknown>([
    getGetV2GetUserProfileQueryKey()[0],
    getGetV1GetNotificationPreferencesQueryKey()[0],
    getGetV1GetUserTimezoneQueryKey()[0],
    getGetV1ListProvidersQueryKey()[0],
    getGetV2ListStoreAgentsQueryKey()[0],
    getGetPlatformConfigQueryKey()[0],
    getGetV2GetPersonalOrganizationContextQueryKey()[0],
    getGetV2ListPendingInvitationsForCurrentUserQueryKey()[0],
    getGetSubscriptionStatusQueryKey()[0],
    getGetTrialsGetTrialStatusQueryKey()[0],
    getGetV1OnboardingStateQueryKey()[0],
  ]);
}

function namesOrganization(part: unknown) {
  return typeof part === "object" && part !== null && "organizationId" in part;
}

/**
 * Empties everything loaded so far, flags aside, and asks for nothing: a
 * switch calls it at once, so no frame shows the last organization's data in
 * the next, and the provider's reset asks again once the page names the new
 * one. A request sent before then would go out for the old one.
 */
export function emptyScopedQueries() {
  getQueryClient()
    .getQueryCache()
    .findAll({
      predicate: (query) => query.queryKey[0] !== FLAG_QUERIES.queryKey[0],
    })
    .forEach((query) => query.reset());
}

/**
 * Whether the server's last answer has organizations off for the account, read
 * as every screen reads it.
 * False while it hasn't answered: not knowing is not off.
 */
export function areOrganizationsOff() {
  return getQueryClient()
    .getQueryCache()
    .findAll({ ...FLAG_QUERIES, type: "active" })
    .some((query) => {
      const { value, resolved } = readFlag(
        query.state.data as FlagsResponse | undefined,
        Flag.SHOW_ORG_SETTINGS,
      );
      return resolved && value !== true;
    });
}

/**
 * Asks for the account's flags again. The last ones stand until it answers.
 * Resolves then, or after FLAGS_MAX_WAIT_MS, so a request that never answers
 * can't hold up whoever waits for it.
 */
export function refreshFlags() {
  return new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, FLAGS_MAX_WAIT_MS);
    void getQueryClient()
      .invalidateQueries(FLAG_QUERIES)
      .finally(() => {
        clearTimeout(timer);
        resolve();
      });
  });
}

/**
 * `refreshFlags`, for somebody who presses "Try Again": a request that still
 * hangs gives way to a new one. Without this it would be waited for again, as
 * React Query joins a first request that is out. The last answer stands.
 */
export async function refreshHangingFlags() {
  await getQueryClient().cancelQueries(FLAG_QUERIES);
  return refreshFlags();
}
