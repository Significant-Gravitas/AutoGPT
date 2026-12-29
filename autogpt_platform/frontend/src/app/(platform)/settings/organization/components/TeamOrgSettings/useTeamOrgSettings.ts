"use client";

import { useAddressParam } from "../../useAddressParam";
import { resolveTab } from "./helpers";

export function useTeamOrgSettings() {
  const [tab, setTab] = useAddressParam("tab");
  return { activeTab: resolveTab(tab), setTab };
}
