"use client";

import {
  getGetV1GetUserCreditsQueryKey,
  useGetV1GetUserCredits,
} from "@/app/api/__generated__/endpoints/credits/credits";
import {
  getOrgWalletQueryOptions,
  isForbiddenError,
} from "@/services/org-team/org-wallet";
import { useActiveOrgWallet } from "@/services/org-team/useActiveOrgWallet";

// The open wallet's balance: the person's own, or in a team organization the
// organization's, which the server shows its owner and billing managers alone.
export function useAutomationCreditsBalance({ enabled = true } = {}) {
  const wallet = useActiveOrgWallet();
  const scoped = getOrgWalletQueryOptions(
    getGetV1GetUserCreditsQueryKey(),
    wallet,
  );

  const query = useGetV1GetUserCredits({
    request: scoped.request,
    query: {
      ...scoped.query,
      enabled,
      select: (res) => {
        const raw = res.data as { credits?: number } | undefined;
        return typeof raw?.credits === "number" ? raw.credits : null;
      },
    },
  });

  return {
    balanceCents: query.data ?? null,
    isLoading: query.isLoading,
    isError: query.isError,
    isForbidden: wallet.isTeamOrg && isForbiddenError(query.error),
    refetch: query.refetch,
  };
}
