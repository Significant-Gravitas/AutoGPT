import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { retryUnless } from "@/lib/react-query/retry-unless";
import type { QueryClient } from "@tanstack/react-query";

/** The server answers 403 while teams' experts are closed for the account:
 *  show nothing about them. */
export function isTeamExpertsClosed(error: unknown) {
  return error instanceof ApiError && error.status === 403;
}

/** The app's usual retries, but none once the answer is that they are closed. */
export function retryUnlessClosed(queryClient: QueryClient) {
  return retryUnless(queryClient, isTeamExpertsClosed);
}
