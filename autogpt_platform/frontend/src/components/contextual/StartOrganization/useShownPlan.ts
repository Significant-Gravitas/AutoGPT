import { useState } from "react";

import type { CreatingState, WaitingPlan } from "./helpers";

/**
 * While an organization is being created, its form stays the one that was
 * sent, whatever is read about the plan meanwhile: another one, or none, as
 * the server has already started it. It also stays while nobody can tell
 * whether that is so.
 */
export function useShownPlan(latest: WaitingPlan | null) {
  const [sent, setSent] = useState<WaitingPlan | null>(null);
  const [creating, setCreating] = useState<CreatingState>(null);
  const plan = sent ?? latest;

  function handleCreating(next: CreatingState) {
    setSent(next && plan);
    setCreating(next);
  }

  return { plan, isCreating: creating === "sending", handleCreating };
}
