import { useGetV2SpendByTeamAndPerson } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

interface Args {
  from?: Date;
  to?: Date;
  enabled?: boolean;
}

// The active organization's spend, as much of it as the viewer's role covers.
export function useOrgSpend({ from, to, enabled = true }: Args) {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  return useGetV2SpendByTeamAndPerson(
    organizationID ?? "",
    { from: asQueryDate(from), to: asQueryDate(to) },
    {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: enabled && Boolean(organizationID),
        select: (response) =>
          response.status === 200 ? response.data : undefined,
      },
    },
  );
}

// Orval writes a Date into the address with String(), which the server can't
// read, so the ISO text goes in its place.
function asQueryDate(date: Date | undefined) {
  return date?.toISOString() as unknown as Date | undefined;
}
