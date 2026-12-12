import type { HomeTaskStarterView } from "../../types";

/** Why a starter is offered, as its pill says it. A clause that reads after
 *  "Because" (the plan's "Because listings eat your evenings.", or a bare
 *  "tracking key metrics is a big pain point") goes under the label, without
 *  its own "Because" or closing full stop. A reason that is a sentence of
 *  its own ("Most founders start here.") stands alone, with no label. */
export function starterReason(why: string) {
  const reason = why.trim();
  if (!reason) return null;
  const clause = reason.replace(/^because\s+/i, "");
  if (clause !== reason || /^[a-z]/.test(clause)) {
    return { label: "Because", text: clause.replace(/\.$/, "") };
  }
  return { label: null, text: reason };
}

/** The starter after `current` in the list, back to the first past the
 *  last: what "Show me another" leads with. */
export function nextStarter(
  starters: HomeTaskStarterView[],
  current: HomeTaskStarterView,
) {
  const index = starters.findIndex((item) => item.id === current.id);
  return starters[(index + 1) % starters.length];
}
