"use client";

import { usePostV2SelfJoinOpenWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useToast } from "@/components/molecules/Toast/use-toast";

interface Args {
  orgId: string | null;
  team: TeamResponse;
  onJoined: () => Promise<void>;
}

export function useJoinTeamToShare({ orgId, team, onJoined }: Args) {
  const { toast } = useToast();
  const { mutateAsync: joinTeam, isPending: isJoining } =
    usePostV2SelfJoinOpenWorkspace();

  async function handleJoin() {
    if (!orgId) return;
    try {
      await joinTeam({ orgId, wsId: team.id });
    } catch (error: unknown) {
      toast({
        title: "Couldn't join team",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
      return;
    }
    toast({ title: `Joined ${team.name}`, variant: "success" });
    await onJoined();
  }

  return {
    canJoin: team.join_policy === "OPEN",
    isJoining,
    handleJoin,
  };
}
