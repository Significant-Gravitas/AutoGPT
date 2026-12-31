"use client";

import {
  getGetV1GetUserCreditsQueryKey,
  useGetV1GetUserCredits,
} from "@/app/api/__generated__/endpoints/credits/credits";
import { formatCents } from "@/app/(platform)/settings/billing/helpers";
import { getOrgWalletQueryOptions } from "@/services/org-team/org-wallet";

interface Args {
  orgId: string;
  isEnabled: boolean;
}

// The organization's credits, "$2,174.40", which the server tells its owner
// and billing managers.
export function useOrgBalance({ orgId, isEnabled }: Args) {
  const { request, query } = getOrgWalletQueryOptions(
    getGetV1GetUserCreditsQueryKey(),
    { organizationID: orgId, isTeamOrg: true },
  );
  const { data } = useGetV1GetUserCredits({
    request,
    query: {
      ...query,
      enabled: isEnabled,
      select: (response) => {
        const { credits } = response.data as { credits?: number };
        return typeof credits === "number" ? formatCents(credits) : null;
      },
    },
  });
  return data ?? null;
}
