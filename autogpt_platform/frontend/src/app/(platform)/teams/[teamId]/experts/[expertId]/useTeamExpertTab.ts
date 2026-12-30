import { parseAsStringLiteral, useQueryState } from "nuqs";

/** The tabs that are built, in their order. */
export const TEAM_EXPERT_TABS = [
  "basics",
  "routines",
  "workflows",
  "limits",
] as const;
export type TeamExpertTab = (typeof TEAM_EXPERT_TABS)[number];

const tabParser = parseAsStringLiteral(TEAM_EXPERT_TABS)
  .withDefault("basics")
  .withOptions({ history: "push" });

/** The open tab, kept in the address: the back button and a copied link keep
 *  it. A tab that isn't there opens the Overview. */
export function useTeamExpertTab() {
  const [tab, setTab] = useQueryState("tab", tabParser);

  function openTab(value: string) {
    void setTab(tabParser.parse(value) ?? "basics");
  }

  return { tab, openTab };
}
