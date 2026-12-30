"use client";

import { useRouter } from "next/navigation";

import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  orgID: string;
  teamID: string;
}

/** New work from a team's place starts in that team, and so does what is made
 *  after it, until another team is picked. */
export function useTeamPlaceHeader({ orgID, teamID }: Args) {
  const router = useRouter();

  function startChat() {
    setLastUsedTeam(orgID, teamID);
    router.push("/home");
  }

  function startWorkflow() {
    setLastUsedTeam(orgID, teamID);
    router.push("/build");
  }

  return { startChat, startWorkflow };
}
