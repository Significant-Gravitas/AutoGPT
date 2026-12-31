"use client";

import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

// Whether the account may create an organization: only with
// access of its own, not access inherited through someone else's team
// organization. Anything but a yes from the backend reads as no. With
// organizations off nothing is asked: every page has the menu's button.
//
// The same answer names the caller's personal organization, but only
// OrgTeamProvider records that, from its own lookup: it can tell which
// sign-in a lookup belongs to, and a cached answer here can't.
export function useCanCreateOrganization() {
  const isOn = useGetFlag(Flag.SHOW_ORG_SETTINGS) === true;
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      enabled: isOn,
      // As `useWaitingPlan`, which reads the same answer.
      retry: false,
      select: (res) =>
        res.status === 200 && res.data.can_create_organization === true,
    },
  });

  return isOn && data === true;
}
