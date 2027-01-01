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
import { useOpeningWallet } from "@/services/org-team/useOpeningWallet";

// The open wallet's balance: the person's own, or in a team organization the
// organization's, which the server shows its owner and billing managers alone.
export function useAutomationCreditsBalance({ enabled = true } = {}) {
  const wallet = useActiveOrgWallet();
  const { mayAsk, mayShow } = useOpeningWallet();
  const scoped = getOrgWalletQueryOptions(
    getGetV1GetUserCreditsQueryKey(),
    wallet,
  );

  const query = useGetV1GetUserCredits({
    request: scoped.request,
    query: {
      ...scoped.query,
      enabled: enabled && mayAsk,
      select: (res) => {
        const raw = res.data as { credits?: number } | undefined;
        return typeof raw?.credits === "number" ? raw.credits : null;
      },
    },
  });

  return {
    balanceCents: mayShow ? (query.data ?? null) : null,
    isLoading: query.isLoading || (enabled && !mayShow),
    isError: query.isError,
    isForbidden: wallet.isTeamOrg && isForbiddenError(query.error),
    refetch: query.refetch,
  };
}
