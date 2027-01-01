import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "./helpers";

// General in an organization other than the open one, whose teams the store
// doesn't hold. A builder link can lead to one.
export function useOtherOrgGeneral(orgId: string | null) {
  const { data, isError, refetch } = useGetV2ListWorkspaces(
    orgId ?? "",
    undefined,
    {
      request: getTenantRequestInit(orgId, null),
      query: { enabled: orgId !== null, select: okData },
    },
  );
  const generalId = data?.find((team) => team.is_default)?.id ?? null;
  return {
    generalId,
    hasFailed: orgId !== null && !generalId && (isError || Boolean(data)),
    retry: () => void refetch(),
  };
}
