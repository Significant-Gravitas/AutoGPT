import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  approveTeamExpertSpending,
  enableTeamExpertRoutine,
  resumeTeamExpert,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { trackFunnel } from "@/services/experts/experts-analytics";

export const TEAM_EXPERT_LABELS: Record<
  HomeTeamExpertAction["action"],
  { ask: string; done: string }
> = {
  resume: { ask: "Resume", done: "Resumed" },
  approve_more: { ask: "Approve more", done: "Approved" },
  take_over: { ask: "Take it over", done: "It's yours now" },
};

/** The routine as it was shown, and when it runs now, if its time has passed. */
export interface TakeOver {
  version: string;
  newTime?: Date;
}

/** What someone who manages a team's experts does about one of the items. */
export function useTeamExpertAction(item: HomeAttentionItem) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [isPending, setIsPending] = useState(false);

  async function act(action: HomeTeamExpertAction, takeOver?: TakeOver) {
    setIsPending(true);
    try {
      const said = await callFor(action, takeOver);
      trackFunnel("home_attention_actioned", {
        kind: item.kind,
        action: action.action,
      });
      toast({
        title: TEAM_EXPERT_LABELS[action.action].done,
        description: said,
      });
      return true;
    } catch (error) {
      toast({
        title: "That didn't work",
        description: error instanceof Error ? error.message : "Try again.",
        variant: "destructive",
      });
      return false;
    } finally {
      setIsPending(false);
      // Also after a failure: someone else may have seen to it. Nothing here waits.
      void queryClient.invalidateQueries({
        queryKey: getGetHomeDashboardQueryKey(),
      });
    }
  }

  return { act, isPending };
}

async function callFor(action: HomeTeamExpertAction, takeOver?: TakeOver) {
  const place = [
    action.organization_id,
    action.team_id,
    action.expert_id,
  ] as const;
  if (action.action === "resume") {
    await resumeTeamExpert(...place);
    return undefined;
  }
  if (action.action === "approve_more") {
    await approveTeamExpertSpending(...place);
    return undefined;
  }
  if (!action.routine_id) throw new Error("There is no routine to take over.");
  // With no choice of connections it keeps the ones picked for it.
  const taken = await enableTeamExpertRoutine(...place, action.routine_id, {
    version: takeOver?.version,
    run_at: takeOver?.newTime,
  });
  return taken.status === 200 ? taken.data.notice : undefined;
}
