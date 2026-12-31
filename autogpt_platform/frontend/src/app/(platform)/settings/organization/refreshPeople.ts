import type { QueryClient } from "@tanstack/react-query";

import { getGetV2ListPendingInvitationsQueryKey } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  getGetV2GetOrganizationPlanQueryKey,
  getGetV2ListOrganizationMembersQueryKey,
} from "@/app/api/__generated__/endpoints/orgs/orgs";

// Members, invitations and the plan's seats change together.
export function refreshPeople(queryClient: QueryClient, orgId: string) {
  const queryKeys = [
    getGetV2ListOrganizationMembersQueryKey(orgId),
    getGetV2ListPendingInvitationsQueryKey(orgId),
    getGetV2GetOrganizationPlanQueryKey(orgId),
  ];
  return Promise.all(
    queryKeys.map((queryKey) => queryClient.invalidateQueries({ queryKey })),
  );
}
