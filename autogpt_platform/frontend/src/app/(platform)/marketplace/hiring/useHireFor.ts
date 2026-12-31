import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { JUST_YOU, useHireTargetStore } from "@/services/experts/hire-target";
import { useCompany } from "@/services/org-team/useCompany";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { type HiringTeam, useHiringTeams } from "./useHiringTeams";

export function isFree({ mayHire, hasExpert }: HiringTeam) {
  return mayHire && !hasExpert;
}

export function isUnanswered({ isLoading, isFailed }: HiringTeam) {
  return isLoading || isFailed;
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
  const { hiringTeams, isPending, askAgain } = useHiringTeams(
    company,
    templateID,
  );
  const chosen = useHireTargetStore((state) => state.chosen);
  const choose = useHireTargetStore((state) => state.choose);
  const { isReadOnly } = useOrgPlanStatus();
  const mayHireForTeams = hiringTeams.some(({ mayHire }) => mayHire);

  const wanted = getWanted();
  // A team that hasn't answered stays among them: a hire never leaves out
  // somebody who is wanted without saying so.
  const possible = hiringTeams.filter(
    (option) => isFree(option) || isUnanswered(option),
  );
  const targets: HireTargets = {
    isYou: !isYours && wanted.includes(JUST_YOU),
    // In the order they were ticked in.
    teams: wanted.flatMap((id) =>
      possible.filter(({ team }) => team.id === id),
    ),
  };

  const canPickTeams =
    company !== null &&
    !isPending &&
    (mayHireForTeams || targets.teams.some(isUnanswered));

  function getWanted() {
    if (!company) return [JUST_YOU];
    // A team that hasn't answered never turns into a hire for the person alone.
    if (chosen?.orgID === company.id) {
      const teams = hiringTeams.filter(
        (option) =>
          chosen.ids.includes(option.team.id) &&
          (option.mayHire || isUnanswered(option)),
      );
      if (!mayHireForTeams && teams.length === 0) return [JUST_YOU];
      const ids = chosen.ids.filter(
        (id) => id === JUST_YOU || teams.some(({ team }) => team.id === id),
      );
      // With nobody left whom they may hire for, it starts as if nothing had
      // been chosen. Having taken everybody off is a choice.
      if (ids.length > 0 || chosen.ids.length === 0) return ids;
    }
    const last = getLastUsedTeam(company.id);
    const isPossible = hiringTeams.some(
      (option) =>
        option.team.id === last && (option.mayHire || isUnanswered(option)),
    );
    return last && isPossible ? [last] : [JUST_YOU];
  }

  return {
    company,
    hiringTeams,
    /** Whether there is a choice at all. */
    canPickTeams,
    /** Not known yet who the hire is for: nothing may be hired meanwhile. */
    isPending,
    /** One of the teams it is for hasn't answered yet: nothing is hired. */
    isUndecided: targets.teams.some(isUnanswered),
    /** Those of them that couldn't be asked. */
    failedTeams: targets.teams.filter(({ isFailed }) => isFailed),
    askAgain,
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
        ...possible.map(({ team }) => team.id),
      ];
      const kept = wanted.filter((id) => !offered.includes(id));
      choose({ orgID: company.id, ids: [...kept, ...ids] });
    },
  };
}

export type HireFor = ReturnType<typeof useHireFor>;
