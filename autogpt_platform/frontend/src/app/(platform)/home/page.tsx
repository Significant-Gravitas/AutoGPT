"use client";

import { CopilotPage } from "../copilot/CopilotPage";
import { useOrgTeamStore } from "@/services/org-team/store";

export default function HomePage() {
  // Rebuilt on an organization switch only, never as the workspace first
  // loads: that would drop what the page already shows.
  const switchCount = useOrgTeamStore((state) => state.switchCount);
  return <CopilotPage key={switchCount} />;
}
