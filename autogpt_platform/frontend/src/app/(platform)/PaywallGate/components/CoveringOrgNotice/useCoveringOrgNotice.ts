import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";

export function useCoveringOrgNotice() {
  const { data: coveringOrgID } = useGetV2GetPersonalOrganizationContext({
    query: {
      select: (res) =>
        res.status === 200 ? (res.data.covering_org_id ?? null) : null,
    },
  });
  const coveringOrg = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === coveringOrgID),
  );
  const { openOrganization } = useOrganizationNavigation();

  function openCoveringOrg() {
    if (coveringOrg) openOrganization(coveringOrg.id);
  }

  return { coveringOrg, openCoveringOrg };
}
