import type { QueryClient } from "@tanstack/react-query";

import { getGetV2ListPendingInvitationsQueryKey } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  getGetV2GetOrganizationPlanQueryKey,
  getGetV2ListOrganizationMembersQueryKey,
  getGetV2ListWorkspacesQueryKey,
} from "@/app/api/__generated__/endpoints/orgs/orgs";

// Members, invitations, the plan's seats and who is in which team change
// together.
export function refreshPeople(queryClient: QueryClient, orgId: string) {
  const queryKeys = [
    getGetV2ListOrganizationMembersQueryKey(orgId),
    getGetV2ListPendingInvitationsQueryKey(orgId),
    getGetV2GetOrganizationPlanQueryKey(orgId),
    getGetV2ListWorkspacesQueryKey(orgId),
  ];
  return Promise.all(
    queryKeys.map((queryKey) => queryClient.invalidateQueries({ queryKey })),
  );
}
