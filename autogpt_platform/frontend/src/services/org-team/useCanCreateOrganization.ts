"use client";

import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useEffect } from "react";
import { useOrgTeamStore } from "./store";

interface Args {
  enabled?: boolean;
}

// Whether the account may create or convert an organization: only with
// access of its own, not access inherited through someone else's team
// organization. Anything but a yes from the backend reads as no.
export function useCanCreateOrganization({ enabled = true }: Args = {}) {
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      enabled,
      select: (res) => (res.status === 200 ? res.data : null),
    },
  });
  const personalOrgID = data?.id ?? null;

  // The same answer names the caller's own personal organization: recorded,
  // a lost organization gives way to it at once. A different account's
  // answer never reaches here, since signing one in resets the cache.
  useEffect(() => {
    if (personalOrgID) {
      useOrgTeamStore.getState().setPersonalOrgID(personalOrgID);
    }
  }, [personalOrgID]);

  return data?.can_create_organization === true;
}
