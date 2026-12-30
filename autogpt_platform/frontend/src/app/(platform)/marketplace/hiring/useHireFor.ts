import { getListTeamExpertsQueryOptions } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import {
  getLastUsedTeam,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { JUST_YOU, useHireTargetStore } from "@/services/experts/hire-target";
import { retryUnlessClosed } from "@/services/experts/team-experts-closed";
import { type Team, useOrgTeamStore } from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { useCompany } from "@/services/org-team/useCompany";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useQueries, useQueryClient } from "@tanstack/react-query";

const TEAM_EXPERTS_STALE_MS = 60_000;

export interface HiringTeam {
  team: Team;
  mayHire: boolean;
  hasExpert: boolean;
  canChat: boolean;
}

export function isFree({ mayHire, hasExpert }: HiringTeam) {
  return mayHire && !hasExpert;
}

/** Who one hire is for: the person, teams, or both. */
export interface HireTargets {
  isYou: boolean;
  teams: HiringTeam[];
}

interface Args {
  templateID: string;
  /** The person already has this expert themselves. */
  isYours: boolean;
}

/** Who this expert can be hired for, and who is ticked. Outside a company, and
 *  for somebody who may hire for no team, that is the person alone. */
export function useHireFor({ templateID, isYours }: Args) {
  const company = useCompany();
  const allTeams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const chosen = useHireTargetStore((state) => state.chosen);
  const choose = useHireTargetStore((state) => state.choose);
  const { isReadOnly } = useOrgPlanStatus();

  const teams = company
    ? sortTeams(
        allTeams.filter((team) => team.orgId === company.id && !team.isDefault),
        listedTeamIDs ?? [],
      )
    : [];
  const queryClient = useQueryClient();
  const answers = useQueries({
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

  // A team whose experts are closed to this account, or didn't load, is left
  // out: nothing is known about hiring for it.
  const hiringTeams = teams.flatMap((team, index): HiringTeam[] => {
    const answer = answers[index]?.data;
    if (!answer) return [];
    return [
      {
        team,
        mayHire: answer.permissions.can_manage,
        canChat: answer.permissions.can_chat ?? false,
        hasExpert: answer.experts.some(
          (expert) => expert.source_template_id === templateID,
        ),
      },
    ];
  });
  // A team that failed is tried again, but holds nobody up meanwhile.
  const isPending =
    company !== null &&
    (!isLoaded ||
      answers.some((answer) => answer.isPending && answer.failureCount === 0));
  const canPickTeams = !isPending && hiringTeams.some(({ mayHire }) => mayHire);

  const wanted = getWanted();
  const free = hiringTeams.filter(isFree);
  const targets: HireTargets = {
    isYou: !isYours && wanted.includes(JUST_YOU),
    // In the order they were ticked in.
    teams: wanted.flatMap((id) => free.filter(({ team }) => team.id === id)),
  };

  function getWanted() {
    if (!company || !canPickTeams) return [JUST_YOU];
    if (chosen?.orgID === company.id) return chosen.ids;
    const last = getLastUsedTeam(company.id);
    const isHiring = hiringTeams.some(
      ({ team, mayHire }) => mayHire && team.id === last,
    );
    return last && isHiring ? [last] : [JUST_YOU];
  }

  return {
    company,
    hiringTeams,
    /** Whether there is a choice at all. */
    canPickTeams,
    /** Not known yet who the hire is for: nothing may be hired meanwhile. */
    isPending,
    /** The company's plan has ended: nobody can be hired. */
    isReadOnly,
    targets,
    isNobody: !targets.isYou && targets.teams.length === 0,
    isYours,
    ownerTeams: hiringTeams
      .filter(({ hasExpert }) => hasExpert)
      .map(({ team }) => team),
    pickedIDs: wanted.filter(
      (id) =>
        (id === JUST_YOU && targets.isYou) ||
        targets.teams.some(({ team }) => team.id === id),
    ),
    pick: (ids: string[]) => {
      if (!company) return;
      // The ticks hold for every expert: one that this expert can't take now
      // stays for the others.
      const offered = [
        ...(isYours ? [] : [JUST_YOU]),
        ...free.map(({ team }) => team.id),
      ];
      const kept = wanted.filter((id) => !offered.includes(id));
      choose({ orgID: company.id, ids: [...kept, ...ids] });
    },
  };
}

export type HireFor = ReturnType<typeof useHireFor>;
