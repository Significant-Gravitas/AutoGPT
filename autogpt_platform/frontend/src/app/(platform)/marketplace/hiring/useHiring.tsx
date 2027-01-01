import {
  getListTeamExpertsQueryKey,
  hireExpert,
  hireTeamExpert,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import {
  isPaywallError,
  toastIfPlanRequired,
} from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  HIRING_NEEDS_A_PLAN,
  readActiveLimit,
} from "@/services/experts/expert-limit";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import {
  SeeExpertsButton,
  TIME_TO_PRESS_MS,
} from "@/services/experts/SeeExpertsButton";
import {
  pinnedResourceRequest,
  usePrivateResourceScope,
} from "@/services/org-team/private-resource-scope";
import { useOrgTeamStore } from "@/services/org-team/store";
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
  const { seeHired } = useExpertsLabels();
  const [isHiring, setIsHiring] = useState(false);
  // Of this render, so trying again asks in the same organization, also after
  // the person has opened another one.
  const ownRequest = pinnedResourceRequest(usePrivateResourceScope());
  const orgID = useOrgTeamStore((state) => state.activeOrgID);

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
      return { targets, ...getRefusal(error), failures: [] };
    }
  }

  async function askForYou(): Promise<HireOutcome> {
    const targets = { isYou: true, teams: [] };
    try {
      // The server sends the expert's first message, since this hire opens no
      // chat that would.
      await hireExpert(
        { template_id: expert.id, surface: "expert_page", kickoff: true },
        ownRequest,
      );
      return { targets, status: "joined", failures: [] };
    } catch (error) {
      return { targets, ...getRefusal(error), failures: [] };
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
    return endHire({
      expertName: expert.name,
      outcomes,
      seeLabel: seeHired,
      orgID,
      teamID: targets.teams[0]?.team.id,
      onRetry: (again) => void hireForAll(again),
    });
  }

  return {
    hireFor,
    isHiring,
    /** True once nobody is left to hire for: the list may close. */
    hire: async () => {
      const { targets } = hireFor;
      if (hireFor.isUndecided) return false;
      if (targets.teams.length > 0) {
        trackFunnel("hire_started", {
          template_id: expert.id,
          surface: "expert_page",
          team_count: targets.teams.length,
          for_self: targets.isYou,
        });
        return hireForAll(targets);
      }
      if (targets.isYou) hireForYou();
      return true;
    },
  };
}

export type Hiring = ReturnType<typeof useHiring>;

function getRefusal(
  error: unknown,
): Pick<HireOutcome, "status" | "limit" | "error"> {
  if (isPaywallError(error)) return { status: "planless", error };
  const full = readActiveLimit(error);
  return full ? { status: "full", ...full } : { status: "failed" };
}

interface EndHireArgs {
  expertName: string;
  outcomes: HireOutcome[];
  /** The button that leads to the expert, and whose experts it shows. */
  seeLabel: string;
  orgID: string | null;
  teamID?: string;
  onRetry: (targets: HireTargets) => void;
}

// Says how a hire for teams went, and leads to the expert, or offers to try again
// for those it failed for.
function endHire({
  expertName,
  outcomes,
  seeLabel,
  orgID,
  teamID,
  onRetry,
}: EndHireArgs) {
  // Nobody got one, and trying again can't help.
  if (
    outcomes.every(({ status }) => status === "planless") &&
    toastIfPlanRequired(outcomes[0]?.error, HIRING_NEEDS_A_PLAN, orgID)
  ) {
    return false;
  }
  const { title, detail, isGood, retry } = describeOutcome(
    expertName,
    outcomes,
  );
  // Either button has it closed: its answer follows, or the page it leads to.
  const message = toast({
    title,
    description: detail,
    variant: isGood ? "success" : "destructive",
    duration: retry || isGood ? TIME_TO_PRESS_MS : undefined,
    action: retry ? (
      <Button
        variant="secondary"
        size="small"
        onClick={() => {
          message.dismiss();
          onRetry(retry);
        }}
      >
        Try again
      </Button>
    ) : isGood ? (
      <SeeExpertsButton
        label={seeLabel}
        orgID={orgID}
        teamID={teamID}
        onClose={() => message.dismiss()}
      />
    ) : undefined,
  });
  return isGood;
}
