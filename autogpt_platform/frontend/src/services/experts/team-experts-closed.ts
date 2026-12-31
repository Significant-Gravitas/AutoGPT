import { ApiError } from "@/lib/autogpt-server-api/helpers";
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

/** The app's usual retries, but none after an answer that will stay the same. */
export function retryUnless(
  queryClient: QueryClient,
  isFinal: (error: unknown) => boolean,
) {
  const usual = queryClient.getDefaultOptions().queries?.retry ?? 3;
  return (failures: number, error: Error) => {
    if (isFinal(error)) return false;
    if (typeof usual === "function") return usual(failures, error);
    return typeof usual === "number" ? failures < usual : usual;
  };
}
