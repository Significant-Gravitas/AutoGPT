import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2ListOrganizationMembersQueryKey,
  type getV2ListOrganizationMembersResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

// Puts what the server saved into the list the page reads, so it shows before
// the list is read again, and also when that fails.
export function useShowSavedMembers(orgId: string) {
  const queryClient = useQueryClient();

  return async function showSavedMembers(
    change: (member: OrgMemberResponse) => OrgMemberResponse,
  ) {
    const queryKey = getGetV2ListOrganizationMembersQueryKey(orgId);
    await queryClient.cancelQueries({ queryKey });
    queryClient.setQueryData<getV2ListOrganizationMembersResponse>(
      queryKey,
      (list) =>
        list?.status === 200 ? { ...list, data: list.data.map(change) } : list,
    );
  };
}
