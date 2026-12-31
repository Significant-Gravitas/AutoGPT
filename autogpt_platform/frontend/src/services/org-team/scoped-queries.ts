import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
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
