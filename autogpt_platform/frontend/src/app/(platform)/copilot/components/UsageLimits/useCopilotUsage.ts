import {
  getGetV2GetCopilotUsageQueryKey,
  useGetV2GetCopilotUsage,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

/** One organization's usage, apart from the open workspace's and from every
 *  other's, under the prefix that invalidating the usage reaches. */
export function getOrganizationUsageQueryKey(organizationId: string | null) {
  return [...getGetV2GetCopilotUsageQueryKey(), { organizationId }] as const;
}

/** The person's usage in `organizationId`, in their own personal organization
 *  when it is null, or in the open workspace when it isn't given. */
export function useCopilotUsage(organizationId?: string | null) {
  return useGetV2GetCopilotUsage({
    request:
      organizationId === undefined
        ? undefined
        : getTenantRequestInit(organizationId, null),
    query: {
      queryKey:
        organizationId === undefined
          ? getGetV2GetCopilotUsageQueryKey()
          : getOrganizationUsageQueryKey(organizationId),
      select: (response) =>
        response.status === 200 ? response.data : undefined,
      refetchInterval: 30_000,
      staleTime: 10_000,
      // A failed read puts the chat's usage notice on screen, which reads it
      // too: asking again as that mounts would hide the notice, and so on.
      // "Try again" and the poll ask again.
      retryOnMount: organizationId === undefined,
    },
  });
}
