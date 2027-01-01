"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { parseAsStringLiteral, useQueryState } from "nuqs";
import { useState } from "react";

import {
  useGetV2GetWorkspaceDetails,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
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

  // Someone outside is told how much the team holds, which only the list says.
  const { data: teams } = useGetV2ListWorkspaces(
    orgID,
    { detail: "full" },
    { query: { select: okData, enabled: team !== null && !isMember } },
  );
  const listed = teams?.find((each) => each.id === teamID);

  const { isClosed: areExpertsClosed, isLoading: areExpertsLoading } =
    useTeamExperts(isMember ? orgID : null, teamID);
  const { canChange } = useTeamRights(orgID);
  const router = useRouter();
  const search = useSearchParams().toString();
  const [dialog, setDialog] = useState<
    "settings" | "add-people" | "leave" | null
  >(null);

  useRecordTeamUse({ orgID, teamID, isMember });

  return {
    team: team && {
      ...team,
      workflow_count: team.workflow_count ?? listed?.workflow_count ?? null,
    },
    isMember,
    tab: areExpertsClosed && tab === "experts" ? "chats" : tab,
    setTab,
    // Not before it is known, or it goes again in front of whoever has none.
    // A link that opens it has it at once.
    hasExpertsTab:
      !areExpertsClosed && (!areExpertsLoading || tab === "experts"),
    isLoading: teamQuery.isLoading,
    isUnavailable,
    // Once it has been read, a failed read in the background takes nothing
    // away, least of all what somebody is typing in its settings.
    isError: teamQuery.isError && !isUnavailable && !team,
    readAt: teamQuery.dataUpdatedAt,
    isStale: teamQuery.isError,
    refetch: teamQuery.refetch,
    canChange: team !== null && canChange(team),
    dialog,
    setDialog,
    handleLeft: () => router.push("/teams"),
    /** What the address opens in the team, the Members tab say. */
    within: search ? `?${search}` : "",
  };
}
