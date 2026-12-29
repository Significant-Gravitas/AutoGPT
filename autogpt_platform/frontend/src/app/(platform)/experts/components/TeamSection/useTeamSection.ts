import { useListTeamExperts } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import {
  CreateSurface,
  getLastUsedTeam,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { useState } from "react";
import { SETUP_POLL_MS } from "../../helpers";

/** The experts of one of the person's teams: the one they work in, until they
 *  pick another here. The pick is this page's own and is gone after it. */
export function useTeamSection(company: Org | null) {
  const allTeams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const [picked, setPicked] = useState<{ orgID: string; teamID: string }>();

  const teams = company
    ? sortTeams(
        allTeams.filter((team) => team.orgId === company.id),
        listedTeamIDs ?? [],
      )
    : [];
  const team = company
    ? (teams.find(({ id }) => id === picked?.teamID) ??
      teams.find(
        ({ id }) => id === getLastUsedTeam(company.id, CreateSurface.Copilot),
      ) ??
      teams.find(({ isDefault }) => isDefault) ??
      null)
    : null;

  const query = useListTeamExperts(company?.id ?? "", team?.id ?? "", {
    query: {
      enabled: team !== null,
      select: okData,
      refetchInterval: ({ state }) =>
        okData(state.data)?.experts.some(
          (expert) => expert.setup_status === "installing",
        )
          ? SETUP_POLL_MS
          : false,
    },
    request: getTenantRequestInit(company?.id, null),
  });
  // The server answers 403 while a team's experts are closed for the account.
  const isClosed =
    query.error instanceof ApiError && query.error.status === 403;
  const hasPicked = picked !== undefined;

  function pick(teamID: string) {
    if (company) setPicked({ orgID: company.id, teamID });
  }

  return {
    teams,
    // The heading comes with the first answer and then stays, since it is
    // where another team is picked.
    team: !isClosed && (query.data || query.isError || hasPicked) ? team : null,
    pick,
    experts: query.data?.experts ?? [],
    permissions: query.data?.permissions ?? null,
    isLoading: query.isPending,
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}

export type TeamSectionState = ReturnType<typeof useTeamSection>;
export type SectionTeam = Team;
