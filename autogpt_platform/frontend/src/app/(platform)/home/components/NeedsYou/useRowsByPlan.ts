import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgsWork } from "@/services/org-team/useOrgsWork";
import { planOwnerOf, splitByPlan } from "./helpers";
import type { AttentionListRow } from "./useHeldReview";

// The rows as a list shows them: what can be answered, then what waits for a
// plan. `ordered` is the same in one list, for the dialog that steps through it.
export function useRowsByPlan(rows: AttentionListRow[]) {
  const openOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const stoppedOrgs = useOrgsWork([
    ...new Set(rows.flatMap(({ item }) => planOwnerOf(item, openOrgID) ?? [])),
  ]);
  const split = (some: AttentionListRow[]) =>
    splitByPlan(some, stoppedOrgs, openOrgID);
  const { working, waiting } = split(rows);
  return {
    split,
    ordered: [...working, ...waiting.flatMap((org) => org.rows)],
  };
}
