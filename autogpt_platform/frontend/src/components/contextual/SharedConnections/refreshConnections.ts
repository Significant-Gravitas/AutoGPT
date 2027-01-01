import type { QueryClient } from "@tanstack/react-query";

import { getGetV1ListSharedCredentialsQueryKey } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";

// A team's experts, each of them, and what it and its routines may use.
const TEAM_EXPERTS =
  /\/workspaces\/[^/]+\/experts(\/[^/]+(\/(connections|routines))?)?$/;

/** Reads again whatever shows a team's or the organization's connections:
 *  their lists, the experts that use them, and the person's own list. Theirs
 *  come first: a step takes a connection that is on no list for a deleted
 *  one. */
export async function refreshConnections(queryClient: QueryClient) {
  await queryClient.invalidateQueries({
    queryKey: getGetV1ListSharedCredentialsQueryKey(),
  });
  await Promise.all([
    invalidateConnectionQueries(queryClient),
    refreshTeamExperts(queryClient),
  ]);
}

/** Only the experts of teams, and what each of them and its routines may use. */
export function refreshTeamExperts(queryClient: QueryClient) {
  return queryClient.invalidateQueries({
    predicate: ({ queryKey }) => TEAM_EXPERTS.test(String(queryKey[0])),
  });
}
