import { useState } from "react";

import type { WaitingPlan } from "./helpers";

/**
 * While an organization is being created, its form stays the one that was
 * sent, whatever is read about the plan meanwhile: another one, or none, as
 * the server has already started it.
 */
export function useShownPlan(latest: WaitingPlan | null) {
  const [sent, setSent] = useState<WaitingPlan | null>(null);
  const plan = sent ?? latest;

  function handleBusyChange(isBusy: boolean) {
    setSent(isBusy ? plan : null);
  }

  return { plan, isCreating: sent !== null, handleBusyChange };
}
