"use client";

import { useRouter } from "next/navigation";

import {
  CreateSurface,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";

interface Args {
  orgID: string;
  teamID: string;
}

/** New work from a team's place starts in that team: the chat composer and
 *  the builder's save each start on the team their surface last used. */
export function useTeamPlaceHeader({ orgID, teamID }: Args) {
  const router = useRouter();

  function startChat() {
    setLastUsedTeam(orgID, CreateSurface.Copilot, teamID);
    router.push("/home");
  }

  function startWorkflow() {
    setLastUsedTeam(orgID, CreateSurface.BuilderSave, teamID);
    router.push("/build");
  }

  return { startChat, startWorkflow };
}
