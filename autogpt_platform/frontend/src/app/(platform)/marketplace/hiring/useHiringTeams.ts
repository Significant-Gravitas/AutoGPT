import { getListTeamExpertsQueryOptions } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import {
  isTeamExpertsClosed,
  retryUnlessClosed,
} from "@/services/experts/team-experts-closed";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { useQueries, useQueryClient } from "@tanstack/react-query";
import { useHasWaited } from "./useHasWaited";

const TEAM_EXPERTS_STALE_MS = 60_000;
/** So long every team may take to answer. After it one can hire for whoever is
 *  known. */
const LONGEST_WAIT_MS = 2_000;

export interface HiringTeam {
  team: Team;
  mayHire: boolean;
  hasExpert: boolean;
  canChat: boolean;
  /** Its first answer is on its way: nobody can say yet whether it can be
   *  hired for. */
  isLoading: boolean;
  /** It couldn't be asked: nobody can say whether it can be hired for. */
  isFailed: boolean;
}

/** The company's teams, and what is known about hiring this expert for them. */
export function useHiringTeams(company: Org | null, templateID: string) {
  const allTeams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const queryClient = useQueryClient();
  const teams = company
    ? sortTeams(
        allTeams.filter((team) => team.orgId === company.id && !team.isDefault),
        listedTeamIDs ?? [],
      )
    : [];
  const queries = useQueries({
    queries: teams.map((team) =>
      getListTeamExpertsQueryOptions(team.orgId, team.id, {
        query: {
          select: okData,
          staleTime: TEAM_EXPERTS_STALE_MS,
          retry: retryUnlessClosed(queryClient),
        },
        request: getTenantRequestInit(team.orgId, null),
      }),
    ),
  });
  // A team whose experts are closed to this account is left out.
  const answers = teams.flatMap((team, index) => {
    const query = queries[index];
    return query && !isTeamExpertsClosed(query.error) ? [{ team, query }] : [];
  });

  const hiringTeams = answers.map(({ team, query }): HiringTeam => {
    const answer = query.data;
    // Also while a failed first request is tried again.
    const isLoading = query.isPending;
    return {
      team,
      isLoading,
      isFailed: !answer && !isLoading,
      mayHire: answer?.permissions.can_manage ?? false,
      canChat: answer?.permissions.can_chat ?? false,
      hasExpert:
        answer?.experts.some(
          (expert) => expert.source_template_id === templateID,
        ) ?? false,
    };
  });
  // One that failed is tried again, but holds nobody up meanwhile.
  const isAnyLoading = answers.some(
    ({ query }) =>
      query.isPending &&
      query.failureCount === 0 &&
      query.errorUpdateCount === 0,
  );
  const hasWaited = useHasWaited(isAnyLoading, LONGEST_WAIT_MS);

  return {
    hiringTeams,
    isPending: company !== null && (!isLoaded || (isAnyLoading && !hasWaited)),
    /** Asks the teams again that couldn't be asked. */
    askAgain: () => {
      for (const { query } of answers) {
        if (!query.data && !query.isPending) void query.refetch();
      }
    },
  };
}
