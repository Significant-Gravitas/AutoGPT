import type { QueryClient } from "@tanstack/react-query";

import {
  getGetV1GetCreditHistoryQueryKey,
  getGetV1GetUserCreditsQueryKey,
} from "@/app/api/__generated__/endpoints/credits/credits";

// Reads the balance and history again after anything that may have changed them.
export function refreshCredits(queryClient: QueryClient) {
  for (const queryKey of [
    getGetV1GetUserCreditsQueryKey(),
    getGetV1GetCreditHistoryQueryKey(),
  ]) {
    // A read already on its way may have read the credits before the charge
    // added them. While the page has none to show yet, invalidating
    // would wait for that read rather than send a new one, so drop it first:
    // the cancel has to come before the invalidate. This leans on query-core
    // rejecting a cancelled read at once, so the invalidate's fetch doesn't
    // reuse it; the page test for this race fails if that ever changes.
    void queryClient.cancelQueries({ queryKey });
    void queryClient.invalidateQueries({ queryKey });
  }
}
