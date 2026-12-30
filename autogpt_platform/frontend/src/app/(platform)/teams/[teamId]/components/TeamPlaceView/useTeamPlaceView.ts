"use client";

import { parseAsStringLiteral, useQueryState } from "nuqs";
import { useState } from "react";

import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useTeamExperts } from "@/services/experts/useTeamExperts";

import { useTeamRights } from "../../../useTeamRights";
import { TEAM_TABS, isTeamUnavailable } from "../../helpers";
import { useRecordTeamUse } from "./useRecordTeamUse";

interface Args {
  orgID: string;
  teamID: string;
}

export function useTeamPlaceView({ orgID, teamID }: Args) {
  const [tab, setTab] = useQueryState(
    "tab",
    parseAsStringLiteral(TEAM_TABS).withDefault("chats"),
  );
  const teamQuery = useGetV2GetWorkspaceDetails(orgID, teamID, {
    query: {
      select: okData,
      // A team the server hides answers the same every time: say so at once.
      retry: (failures, error) => !isTeamUnavailable(error) && failures < 3,
    },
  });
  const team = teamQuery.data ?? null;
  const isMember = team?.is_member === true;
  const isUnavailable = isTeamUnavailable(teamQuery.error);

  const { isClosed: areExpertsClosed } = useTeamExperts(
    isMember ? orgID : null,
    teamID,
  );
  const { canChange } = useTeamRights(orgID);
  const [dialog, setDialog] = useState<"settings" | "add-people" | null>(null);

  useRecordTeamUse({ orgID, teamID, isMember });

  return {
    team,
    isMember,
    tab: areExpertsClosed && tab === "experts" ? "chats" : tab,
    setTab,
    areExpertsClosed,
    isLoading: teamQuery.isLoading,
    isUnavailable,
    isError: teamQuery.isError && !isUnavailable,
    refetch: teamQuery.refetch,
    canChange: team !== null && canChange(team),
    dialog,
    setDialog,
  };
}
