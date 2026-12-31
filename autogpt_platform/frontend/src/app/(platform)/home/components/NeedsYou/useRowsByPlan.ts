import { useOrgsWork } from "@/services/org-team/useOrgsWork";
import { planOwnerOf, splitByPlan } from "./helpers";
import type { AttentionListRow } from "./useHeldReview";

// The rows as a list shows them: what can be answered, then what waits for a
// plan. `ordered` is the same in one list, for the dialog that steps through it.
export function useRowsByPlan(rows: AttentionListRow[]) {
  const stoppedOrgs = useOrgsWork([
    ...new Set(rows.flatMap(({ item }) => planOwnerOf(item) ?? [])),
  ]);
  const { working, waiting } = splitByPlan(rows, stoppedOrgs);
  return {
    split: (some: AttentionListRow[]) => splitByPlan(some, stoppedOrgs),
    ordered: [...working, ...waiting.flatMap((org) => org.rows)],
  };
}
