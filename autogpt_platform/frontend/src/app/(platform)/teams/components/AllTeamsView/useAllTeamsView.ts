"use client";

import { useState } from "react";

import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgDetails } from "@/services/org-team/useOrgDetails";

import { countLabel, groupTeams, matchTeams, whoCanStart } from "../../helpers";
import { useArrivalMarker } from "../../useArrivalMarker";
import { useTeamRights } from "../../useTeamRights";
import { useJoinTeams } from "./useJoinTeams";
import { useTeamDialogs } from "./useTeamDialogs";

// A list this long can be read at a glance.
const MAX_TEAMS_WITHOUT_SEARCH = 7;

interface Args {
  orgID: string;
  orgName: string;
}

export function useAllTeamsView({ orgID, orgName }: Args) {
  const [query, setQuery] = useState("");
  const [newTeamName, setNewTeamName] = useState("");

  const org = useOrgTeamStore((state) =>
    state.orgs.find((each) => each.id === orgID),
  );
  const {
    isOrgAdmin,
    members,
    canChange,
    isLoading: areRightsLoading,
  } = useTeamRights(orgID);
  const { organization } = useOrgDetails({ organizationID: orgID });
  const [isNewTeamOpen, setIsNewTeamOpen] = useArrivalMarker("new");
  const { joinedIDs, isJoining, join } = useJoinTeams(orgID);

  const teamsQuery = useGetV2ListWorkspaces(
    orgID,
    { detail: "full" },
    { query: { select: okData } },
  );
  const teams = teamsQuery.data;
  const dialogs = useTeamDialogs(teams);
  const hasSearch = (teams?.length ?? 0) > MAX_TEAMS_WITHOUT_SEARCH;
  const typed = hasSearch ? query.trim() : "";
  const found = matchTeams(teams ?? [], typed, orgName);
  const groups = groupTeams(found, joinedIDs);
  const isOnlyGeneral = teams?.length === 1;

  function hasJoined(team: TeamResponse) {
    return team.is_member && groups.open.includes(team);
  }

  return {
    avatarUrl: org?.avatarUrl ?? null,
    about: organization?.description?.trim() || null,
    facts: [
      ...(org ? [countLabel(org.memberCount, "member")] : []),
      // Somebody who isn't shown every team can't be told this is the only one.
      ...(teams && (isOrgAdmin || !isOnlyGeneral)
        ? [countLabel(teams.length, "team")]
        : []),
    ],
    ...groups,
    openCount: groups.open.filter((team) => !team.is_member).length,
    isOnlyGeneral,
    isInEveryOpenTeam: !typed && found.length > 1 && !groups.open.length,
    hasSearch,
    query,
    setQuery,
    // What was typed, when no team holds it.
    missed: typed && !found.length ? typed : "",
    whoCanStart: isOrgAdmin ? "" : whoCanStart(members),
    isLoading: teamsQuery.isLoading,
    isError: teamsQuery.isError && !teams,
    refetch: teamsQuery.refetch,
    hasJoined,
    isJoining,
    join,
    isOrgAdmin,
    areRightsLoading,
    isNewTeamOpen: isOrgAdmin && isNewTeamOpen,
    newTeamName,
    openNewTeam: (name = "") => {
      setNewTeamName(name);
      setIsNewTeamOpen(true);
    },
    closeNewTeam: () => setIsNewTeamOpen(false),
    canChange,
    ...dialogs,
  };
}
