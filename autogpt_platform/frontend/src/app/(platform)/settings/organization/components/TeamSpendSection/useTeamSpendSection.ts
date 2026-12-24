"use client";

import { useGetV2SpendByTeamAndPerson } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

export function useTeamSpendSection(orgId: string) {
  const query = useGetV2SpendByTeamAndPerson(orgId, undefined, {
    query: {
      enabled: Boolean(orgId),
      select: (res) => res.data as OrgSpend,
    },
  });

  return {
    spend: query.data ?? null,
    isLoading: query.isLoading,
    isError: query.isError,
    refetch: query.refetch,
  };
}
