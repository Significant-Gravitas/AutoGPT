import { grantExpertCredentials } from "@/app/api/__generated__/endpoints/experts/experts";
import type { QueryClient } from "@tanstack/react-query";
import { invalidateExpertGrantQueries } from "./invalidate-experts";

/** Grants one credential to an expert and refreshes every list that shows
 *  it. Returns false when the grant did not land; the caller keeps the
 *  credential and tells the user, since the connection itself succeeded.
 *  `awaitRefresh: false` returns once the grant landed, for a caller that
 *  doesn't read those lists next. */
export async function grantToExpert(
  queryClient: QueryClient,
  expertId: string,
  credentialId: string,
  request: RequestInit,
  { awaitRefresh = true }: { awaitRefresh?: boolean } = {},
): Promise<boolean> {
  try {
    const response = await grantExpertCredentials(
      expertId,
      { credential_ids: [credentialId] },
      request,
    );
    if (response.status !== 200) return false;
  } catch {
    return false;
  }
  const refresh = invalidateExpertGrantQueries(queryClient, expertId);
  if (awaitRefresh) await refresh;
  return true;
}
