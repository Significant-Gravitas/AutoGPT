import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";

/** The tabs that are built, in their order. */
export const TEAM_EXPERT_TABS = [
  "basics",
  "routines",
  "workflows",
  "limits",
] as const;
export type TeamExpertTab = (typeof TEAM_EXPERT_TABS)[number];

const tabParser = parseAsStringLiteral(TEAM_EXPERT_TABS).withDefault("basics");

/** The open tab, kept in the address: the back button and a copied link keep
 *  it. A tab that isn't there opens the Overview. */
export function useTeamExpertTab() {
  const [{ tab }, setAddress] = useQueryStates(
    { tab: tabParser, routine: parseAsString },
    { history: "push" },
  );

  // What was open in a tab doesn't wait there for the next visit.
  function openTab(value: string) {
    void setAddress({ tab: tabParser.parse(value) ?? "basics", routine: null });
  }

  return { tab, openTab };
}
