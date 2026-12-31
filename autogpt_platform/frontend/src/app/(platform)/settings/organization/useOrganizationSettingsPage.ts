"use client";

import { useGetV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgTeamStore } from "@/services/org-team/store";

export function useOrganizationSettingsPage() {
  const { user } = useAuth();
  const { activeOrgID, orgs, isLoaded: isOrgContextLoaded } = useOrgTeamStore();
  const activeOrg = orgs.find((org) => org.id === activeOrgID);

  const orgQuery = useGetV2GetOrganizationDetails(activeOrgID ?? "", {
    query: {
      enabled: Boolean(activeOrgID),
      select: (res) => res.data as OrgResponse,
    },
  });

  const membersQuery = useGetV2ListOrganizationMembers(activeOrgID ?? "", {
    query: {
      enabled: Boolean(activeOrgID),
      select: (res) => res.data as OrgMemberResponse[],
    },
  });

  const members = membersQuery.data ?? [];
  const currentMember = members.find((m) => m.user_id === user?.id) ?? null;
  const isOwner = Boolean(currentMember?.is_owner);
  const isAdmin = Boolean(currentMember?.is_owner || currentMember?.is_admin);

  return {
    org: orgQuery.data ?? null,
    members,
    currentMember,
    isOwner,
    isAdmin,
    isLoading:
      !isOrgContextLoaded || orgQuery.isLoading || membersQuery.isLoading,
    // Not when reading again fails: what is open on the page would be lost.
    isError: orgQuery.isLoadingError || membersQuery.isLoadingError,
    errorMessage:
      activeOrg && !activeOrg.isPersonal
        ? `We couldn't load ${activeOrg.name}'s settings.`
        : "Failed to load organization",
    refetchMembers: membersQuery.refetch,
    refetchOrg: orgQuery.refetch,
  };
}
