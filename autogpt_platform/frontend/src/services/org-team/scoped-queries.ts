import {
  getGetFeatureFlagsQueryKey,
  type getFeatureFlagsResponse,
} from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { getQueryClient } from "@/lib/react-query/queryClient";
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
 * Whether the server's last answer has organizations off for the account.
 * False while it hasn't answered: not knowing is not off.
 */
export function areOrganizationsOff() {
  return getQueryClient()
    .getQueryCache()
    .findAll({ ...FLAG_QUERIES, type: "active" })
    .some((query) => {
      const response = query.state.data as getFeatureFlagsResponse | undefined;
      if (response?.status !== 200) return false;
      const { flags, configured } = response.data;
      const isAnswered = Flag.SHOW_ORG_SETTINGS in flags || !configured;
      return isAnswered && flags[Flag.SHOW_ORG_SETTINGS] !== true;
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
