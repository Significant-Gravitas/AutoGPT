import {
  getGetV1GetNotificationPreferencesQueryKey,
  getGetV1GetUserTimezoneQueryKey,
} from "@/app/api/__generated__/endpoints/auth/auth";
import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { getGetV1ListProvidersQueryKey } from "@/app/api/__generated__/endpoints/integrations/integrations";
import {
  getGetV2GetUserProfileQueryKey,
  getGetV2ListStoreAgentsQueryKey,
} from "@/app/api/__generated__/endpoints/store/store";
import { getQueryClient } from "@/lib/react-query/queryClient";
import {
  type FlagsResponse,
  readFlag,
} from "@/services/feature-flags/last-answer";
import { Flag } from "@/services/feature-flags/use-get-flag";
import type { Query } from "@tanstack/react-query";

const FLAG_QUERIES = { queryKey: getGetFeatureFlagsQueryKey() };
const FLAGS_MAX_WAIT_MS = 5_000;

// Answers that are the same whichever organization is open. Add one only
// after reading its route on the server: it may take neither an organization
// nor a team.
const SAME_IN_EVERY_ORGANIZATION = new Set<unknown>([
  getGetV2GetUserProfileQueryKey()[0],
  getGetV1GetNotificationPreferencesQueryKey()[0],
  getGetV1GetUserTimezoneQueryKey()[0],
  getGetV1ListProvidersQueryKey()[0],
  getGetV2ListStoreAgentsQueryKey()[0],
]);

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
 * somebody may be typing through: what has loaded and is the same in every
 * organization stays, so the parts of the page that show it aren't rebuilt.
 */
export function resetQueriesForFirstOrganization() {
  void getQueryClient().resetQueries({
    predicate: (query) =>
      query.queryKey[0] !== FLAG_QUERIES.queryKey[0] &&
      !isSameInEveryOrganization(query),
  });
}

function isSameInEveryOrganization({ queryKey, state }: Query) {
  const [path, ...rest] = queryKey;
  return (
    state.status === "success" &&
    SAME_IN_EVERY_ORGANIZATION.has(path) &&
    !rest.some(namesOrganization)
  );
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
