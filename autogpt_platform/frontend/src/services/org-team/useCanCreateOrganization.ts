"use client";

import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";

// Whether the account may create an organization: only with
// access of its own, not access inherited through someone else's team
// organization. Anything but a yes from the backend reads as no.
//
// The same answer names the caller's personal organization, but only
// OrgTeamProvider records that, from its own lookup: it can tell which
// sign-in a lookup belongs to, and a cached answer here can't.
export function useCanCreateOrganization() {
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      select: (res) =>
        res.status === 200 && res.data.can_create_organization === true,
    },
  });

  return data === true;
}
