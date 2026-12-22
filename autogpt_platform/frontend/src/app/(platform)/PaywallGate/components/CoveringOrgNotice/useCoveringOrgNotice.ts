import {
  useGetV2GetPersonalOrganizationContext,
  useGetV2ListUserOrganizations,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";
import { useEffect } from "react";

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
  // A company joined since the organizations were listed, on another device
  // say, isn't in the list yet: it is read again, so the way back names it.
  const isUnlisted = !!coveringOrgID && !coveringOrg;
  const { data: listed } = useGetV2ListUserOrganizations({
    query: {
      enabled: isUnlisted,
      staleTime: 0,
      select: (res) =>
        res.status === 200
          ? (res.data as OrgResponse[]).map(normalizeOrg)
          : null,
    },
  });
  useEffect(() => {
    if (isUnlisted && listed?.some((org) => org.id === coveringOrgID)) {
      useOrgTeamStore.getState().setOrgs(listed);
    }
  }, [isUnlisted, listed, coveringOrgID]);
  const { openOrganization } = useOrganizationNavigation();

  function openCoveringOrg() {
    if (coveringOrg) void openOrganization(coveringOrg.id);
  }

  return { coveringOrg, openCoveringOrg };
}
