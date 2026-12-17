import type { QueryClient } from "@tanstack/react-query";

import { getGetV1GetUserTimezoneQueryKey } from "@/app/api/__generated__/endpoints/auth/auth";

/**
 * Refresh everything a time zone save changes: the zone itself, and the
 * collection and page reads, which show and edit their times in it.
 */
export async function invalidateZoneReaders(
  queryClient: QueryClient,
): Promise<void> {
  await Promise.all([
    queryClient.invalidateQueries({
      queryKey: getGetV1GetUserTimezoneQueryKey(),
    }),
    queryClient.invalidateQueries({
      predicate: ({ queryKey }) =>
        /^\/api\/(collections|pages)\//.test(String(queryKey[0])),
    }),
  ]);
}
