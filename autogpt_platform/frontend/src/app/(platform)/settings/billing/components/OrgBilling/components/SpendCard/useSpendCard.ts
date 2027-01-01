import { useState } from "react";

import { useOrgTeams } from "../../../../useOrgTeams";
import type { useSpendDays } from "../../../../useSpendDays";
import { useSpendOfDays } from "../../../../useSpendOfDays";
import { managedTeams, teamKey, wholeTeams } from "./spend-scope";
import { spendLine } from "./spend-words";

export interface OpenedRow {
  team: string;
  person: string | null;
}

interface Args {
  orgName: string;
  spendDays: ReturnType<typeof useSpendDays>;
}

export function useSpendCard({ orgName, spendDays }: Args) {
  const { teams: orgTeams, describeTeam } = useOrgTeams();
  const usage = useSpendOfDays({ spendDays, rowsOf: wholeTeams });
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
    managedNames: managedTeams(orgTeams, teams).map(({ name }) => name),
    seesEveryTeam: usage.spend ? usage.spend.view !== "teams" : null,
    line:
      usage.isLoading || usage.cents === null
        ? null
        : spendLine({ ...usage, cents, days: spendDays.days, orgName }),
    isEmpty: usage.isEmpty,
    isNeverUsed: usage.isNeverUsed,
    isReady: usage.isReady,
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
