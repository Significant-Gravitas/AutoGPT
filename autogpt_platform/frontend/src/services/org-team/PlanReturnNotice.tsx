"use client";

import { useOrgTeamStore } from "./store";
import { usePlanReturn } from "./usePlanReturn";

export function PlanReturnNotice() {
  usePlanReturn(useOrgTeamStore((state) => state.activeOrgID));
  return null;
}
