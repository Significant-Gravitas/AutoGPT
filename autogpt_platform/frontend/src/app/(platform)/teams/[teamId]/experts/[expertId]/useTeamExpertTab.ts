import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";

/** The tabs that are built, in their order. */
export const TEAM_EXPERT_TABS = [
  "basics",
  "routines",
  "runs",
  "workflows",
  "connections",
  "limits",
] as const;
export type TeamExpertTab = (typeof TEAM_EXPERT_TABS)[number];

const tabParser = parseAsStringLiteral(TEAM_EXPERT_TABS);

interface Within {
  /** On Routines the one that is open, on Runs the one whose runs show. */
  routine?: string;
  run?: string;
}

/** The open tab and what is open in it, kept in the address: the back button
 *  and a copied link keep them. A tab that isn't there opens the Overview. */
export function useTeamExpertTab() {
  const [{ tab, routine, run }, setPlace] = useQueryStates(
    {
      tab: tabParser.withDefault("basics"),
      routine: parseAsString,
      run: parseAsString,
    },
    { history: "push" },
  );

  // What was open in one tab means nothing in the next.
  function openTab(next: string, within: Within = {}) {
    void setPlace({
      tab: tabParser.parse(next) ?? "basics",
      routine: within.routine ?? null,
      run: within.run ?? null,
    });
  }

  return {
    tab,
    routine,
    run,
    openTab,
    openRun: (id: string | null) => void setPlace({ run: id }),
  };
}
