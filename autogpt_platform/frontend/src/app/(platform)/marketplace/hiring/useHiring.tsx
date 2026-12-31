import {
  getListTeamExpertsQueryKey,
  hireExpert,
  hireTeamExpert,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import { okData } from "@/app/api/helpers";
import { getExpertLimitCode } from "@/app/(platform)/raise/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import {
  pinnedResourceRequest,
  usePrivateResourceScope,
} from "@/services/org-team/private-resource-scope";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeOutcome, type HireOutcome } from "./helpers";
import { type HireTargets, useHireFor } from "./useHireFor";
import type { HiringTeam } from "./useHiringTeams";

interface Args {
  expert: { id: string; name: string };
  isYours: boolean;
  /** Today's hire for the person alone, which ends in the expert's chat. */
  hireForYou: () => void;
}

/** Hires an expert for whoever is ticked: each of them gets their own, by a
 *  request of their own. */
export function useHiring({ expert, isYours, hireForYou }: Args) {
  const queryClient = useQueryClient();
  const hireFor = useHireFor({ templateID: expert.id, isYours });
  const [isHiring, setIsHiring] = useState(false);
  // Of this render, so trying again asks in the same organization, also after
  // the person has opened another one.
  const ownRequest = pinnedResourceRequest(usePrivateResourceScope());

  async function askForTeam(option: HiringTeam): Promise<HireOutcome> {
    const targets = { isYou: false, teams: [option] };
    const { team } = option;
    try {
      const response = await hireTeamExpert(
        team.orgId,
        team.id,
        { template_id: expert.id },
        getTenantRequestInit(team.orgId, null),
      );
      const hired = okData(response)?.expert;
      const isUnfinished = hired?.setup_status === "failed";
      return {
        targets,
        status: isUnfinished ? "unfinished" : "joined",
        failures: hired?.setup_failures ?? [],
      };
    } catch (error) {
      return { targets, status: getRefusal(error), failures: [] };
    }
  }

  async function askForYou(): Promise<HireOutcome> {
    const targets = { isYou: true, teams: [] };
    trackFunnel("hire_started", {
      template_id: expert.id,
      surface: "expert_page",
    });
    try {
      // Without a surface the server sends the expert's first message itself,
      // since this hire opens no chat that would.
      await hireExpert({ template_id: expert.id }, ownRequest);
      return { targets, status: "joined", failures: [] };
    } catch (error) {
      return { targets, status: getRefusal(error), failures: [] };
    }
  }

  async function hireForAll(targets: HireTargets): Promise<boolean> {
    setIsHiring(true);
    const outcomes = await Promise.all([
      ...(targets.isYou ? [askForYou()] : []),
      ...targets.teams.map(askForTeam),
    ]);
    await Promise.all([
      targets.isYou ? invalidateExpertRosterQueries(queryClient) : null,
      ...targets.teams.map(({ team }) =>
        queryClient.invalidateQueries({
          queryKey: getListTeamExpertsQueryKey(team.orgId, team.id),
        }),
      ),
      queryClient.invalidateQueries({
        queryKey: getGetHomeDashboardQueryKey(),
      }),
    ]);
    setIsHiring(false);
    return endHire(expert.name, outcomes, (again) => void hireForAll(again));
  }

  return {
    hireFor,
    isHiring,
    /** True once nobody is left to hire for: the list may close. */
    hire: async () => {
      const { targets } = hireFor;
      if (hireFor.isUndecided) return false;
      if (targets.teams.length > 0) return hireForAll(targets);
      if (targets.isYou) hireForYou();
      return true;
    },
  };
}

export type Hiring = ReturnType<typeof useHiring>;

// Somebody who has as many experts as they can have is refused again each time.
function getRefusal(error: unknown): HireOutcome["status"] {
  return error instanceof ApiError &&
    getExpertLimitCode(error.response) === "active_expert_limit"
    ? "full"
    : "failed";
}

// Says how a hire for teams went, and offers to try again for those it failed for.
function endHire(
  expertName: string,
  outcomes: HireOutcome[],
  onRetry: (targets: HireTargets) => void,
) {
  const { title, detail, isGood, retry } = describeOutcome(
    expertName,
    outcomes,
  );
  toast({
    title,
    description: detail,
    variant: isGood ? "success" : "destructive",
    // Time to read it and press the button.
    duration: retry ? 10_000 : undefined,
    action: retry ? (
      <Button variant="secondary" size="small" onClick={() => onRetry(retry)}>
        Try again
      </Button>
    ) : undefined,
  });
  return isGood;
}
