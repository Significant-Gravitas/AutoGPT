import { useState } from "react";

import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { useOrgTeams } from "../../../../useOrgTeams";
import { useSpendDays } from "../../../../useSpendDays";
import { useSpendOfDays } from "../../../../useSpendOfDays";
import { sumOf, teamKey, wholeTeams } from "./spend-scope";
import { spendLine } from "./spend-words";

export interface OpenedRow {
  team: string;
  person: string | null;
}

export function useSpendCard(orgName: string) {
  const spendDays = useSpendDays(orgName);
  const { teams: orgTeams, describeTeam } = useOrgTeams();
  const usage = useSpendOfDays({ spendDays, countOf: centsOfWholeTeams });
  // Kept while the panel closes, so its words stay on the way out.
  const [opened, setOpened] = useState<OpenedRow | null>(null);
  const [isPanelOpen, setIsPanelOpen] = useState(false);

  const teams = usage.spend ? wholeTeams(usage.spend) : [];
  const cents = usage.cents ?? 0;

  function open(row: OpenedRow) {
    setOpened(row);
    setIsPanelOpen(true);
  }

  return {
    spendDays,
    teams,
    cents,
    describeTeam,
    // Of a person who manages teams: those teams, used this month or not.
    managedNames: orgTeams
      .filter((team) => team.is_team_admin)
      .map((team) => team.name),
    seesEveryTeam: usage.spend ? usage.spend.view !== "teams" : null,
    line:
      usage.isLoading || usage.cents === null
        ? null
        : spendLine({ ...usage, cents, days: spendDays.days, orgName }),
    isEmpty: usage.isEmpty,
    isNeverUsed: usage.isNeverUsed,
    isError: usage.isError,
    retry: usage.retry,
    opened,
    openedTeam:
      teams.find((team) => opened && teamKey(team) === opened.team) ?? null,
    isPanelOpen,
    open,
    closePanel: () => setIsPanelOpen(false),
  };
}

function centsOfWholeTeams(spend: OrgSpend) {
  return sumOf(wholeTeams(spend));
}
