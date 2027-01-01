"use client";

import { useState } from "react";

import { useGetV2ListPendingInvitations } from "@/app/api/__generated__/endpoints/invitations/invitations";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useNowMinute } from "@/hooks/useNowMinute";

import { matchPeople } from "../../../people";
import { useTeamRights } from "../../../useTeamRights";
import { ROWS_SHOWN, SEARCH_FROM, findMaker, sortMembers } from "./helpers";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useTeamMembersTab({ orgID, team }: Args) {
  const membersQuery = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });

  const now = useNowMinute();
  const { userID, isOrgAdmin, canChange, ownerID } = useTeamRights(orgID);
  const mayChange = canChange(team);
  const [query, setQuery] = useState("");
  const [showsAll, setShowsAll] = useState(false);
  const [openedID, setOpenedID] = useState<string | null>(null);
  const [removingID, setRemovingID] = useState<string | null>(null);

  // Only the organization's owner and admins may read who is invited.
  const { data: invitations } = useGetV2ListPendingInvitations(
    orgID,
    undefined,
    { query: { select: okData, enabled: isOrgAdmin && !team.is_default } },
  );

  // The team, read later, may say that the reader is no longer in it.
  const inIt = (membersQuery.data ?? []).filter(
    (member) => team.is_member || member.user_id !== userID,
  );
  const members = sortMembers(inIt, userID);
  const matching = matchPeople(members, query);
  const isSearching = query.trim() !== "";
  const shown =
    showsAll || isSearching ? matching : matching.slice(0, ROWS_SHOWN);
  const adminCount = members.filter((member) => member.is_admin).length;
  const opened = members.find((member) => member.user_id === openedID) ?? null;

  return {
    now,
    userID,
    ownerID,
    makerID: findMaker(members, team.created_at),
    mayChange,
    members,
    shown,
    hiddenCount: matching.length - shown.length,
    showAll: () => setShowsAll(true),
    // Somebody who is searching needs the field to stop.
    hasSearch: members.length >= SEARCH_FROM || isSearching,
    query,
    setQuery,
    invited: (invitations ?? []).filter(
      (invitation) =>
        invitation.team_ids.includes(team.id) &&
        new Date(invitation.expires_at).getTime() > now,
    ),
    opened,
    isOpenedOnlyAdmin: opened?.is_admin === true && adminCount === 1,
    setOpenedID,
    removing: members.find((member) => member.user_id === removingID) ?? null,
    setRemovingID,
    isLoading: membersQuery.isLoading,
    isError: membersQuery.isError,
    refetch: membersQuery.refetch,
  };
}
