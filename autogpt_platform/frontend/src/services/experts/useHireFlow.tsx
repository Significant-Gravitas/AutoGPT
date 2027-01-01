import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  useHireExpert,
  useUpdateExpertSoul,
} from "@/services/experts/scoped-mutations";
import { Expert } from "@/app/api/__generated__/models/expert";
import { HireResult } from "@/app/api/__generated__/models/hireResult";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  buildVoicePreferences,
  type VoicePickResult,
} from "@/components/organisms/VoicePicker/helpers";
import {
  type ExpertsLabels,
  useExpertsLabels,
} from "@/services/experts/experts-label";
import {
  HIRING_NEEDS_A_PLAN,
  OWN_LIMIT_SENTENCE,
  readActiveLimit,
} from "@/services/experts/expert-limit";
import { trackExperts } from "@/services/experts/experts-analytics";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import { SeeExpertsButton, TIME_TO_PRESS_MS } from "./SeeExpertsButton";
import { getCopilotExpertHref } from "@/services/org-team/builder";
import { useOrgTeamStore } from "@/services/org-team/store";

function celebrate(
  result: HireResult,
  labels: ExpertsLabels,
  orgID: string | null,
) {
  const message = toast({
    title: labels.joined(result.expert.name),
    description:
      result.expert.setup_status === "installing"
        ? "Their skills and workflows are installing."
        : undefined,
    variant: "success",
    duration: TIME_TO_PRESS_MS,
    action: (
      <SeeExpertsButton
        label={labels.seeHired}
        orgID={orgID}
        onClose={() => message.dismiss()}
      />
    ),
  });
}

/** Hiring from the expert page: hire the template, offer a voice pick when
 *  the persona ships writing samples, then celebrate and hand the user to
 *  the expert's first thread. */
export function useHireFlow(expert: Expert | null) {
  const labels = useExpertsLabels();
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const queryClient = useQueryClient();
  const router = useRouter();
  const [hireResult, setHireResult] = useState<HireResult | null>(null);
  const [isVoicePickOpen, setIsVoicePickOpen] = useState(false);
  const pendingCelebrationRef = useRef<HireResult | null>(null);

  const { mutateAsync: hireExpert, isPending: isHiring } = useHireExpert();
  const { mutateAsync: updateSoul, isPending: isSavingVoice } =
    useUpdateExpertSoul();

  function finish() {
    const completedHire = pendingCelebrationRef.current;
    pendingCelebrationRef.current = null;
    setHireResult(null);
    setIsVoicePickOpen(false);
    if (completedHire) {
      celebrate(completedHire, labels, activeOrgID);
      // Hiring isn't installing: hand the user straight to the expert's thread
      // with kickoff=1 so it introduces itself and starts its day-one job.
      router.push(
        getCopilotExpertHref(
          completedHire.expert.id,
          completedHire.expert.organization_id ?? null,
          completedHire.expert.team_id ?? null,
          true,
        ),
      );
    }
  }

  async function hire() {
    if (!expert || !expert.is_template) return;
    try {
      const response = await hireExpert({
        data: { template_id: expert.id, surface: "expert_page" },
      });
      const result = response.data as HireResult;
      await invalidateExpertRosterQueries(queryClient);
      pendingCelebrationRef.current = result;
      setHireResult(result);
      if ((expert.voice_samples ?? []).length > 0) {
        setIsVoicePickOpen(true);
        return;
      }
      finish();
    } catch (error) {
      if (toastIfPlanRequired(error, HIRING_NEEDS_A_PLAN, activeOrgID)) return;
      toast({
        title: `Couldn't hire ${expert.name}`,
        description: readActiveLimit(error)
          ? OWN_LIMIT_SENTENCE
          : "Something went wrong. Please try again.",
        variant: "destructive",
      });
    }
  }

  async function pickVoice(result: VoicePickResult) {
    if (!hireResult || !expert) return;
    const hired = hireResult.expert;
    const voicePreferences = buildVoicePreferences(
      result,
      expert.voice_samples ?? [],
    );
    // Nothing storable (missing sample, blank custom text): keep the hired
    // expert's existing voice instead of blanking it with an empty PATCH.
    if (voicePreferences === null) {
      finish();
      return;
    }
    try {
      await updateSoul({
        expertId: hired.id,
        data: {
          name: hired.name,
          identity: hired.identity,
          voice_preferences: voicePreferences,
          boundaries: hired.boundaries,
        },
      });
      // The hire-time refetch cached the pre-voice expert as fresh; without
      // this, a Soul edit within the stale window would silently write that
      // old description back over the chosen voice.
      await Promise.all([
        invalidateExpertRosterQueries(queryClient),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(hired.id),
        }),
      ]);
    } catch {
      // The hire itself succeeded; keep the picker open so the choice can be
      // retried, and point at the Soul editor as the fallback.
      toast({
        title: "Couldn't save the voice",
        description: "You can set it later in the Soul editor.",
        variant: "destructive",
      });
      return;
    }
    finish();
  }

  function dismiss() {
    if (isVoicePickOpen) {
      trackExperts("hire_flow_abandoned", {
        template_id: expert?.id ?? null,
        stage: "voice",
      });
    }
    finish();
  }

  return {
    hire,
    isHiring,
    isVoicePickOpen,
    hireResult,
    pickVoice,
    skipVoice: finish,
    dismissVoicePick: dismiss,
    isSavingVoice,
  };
}
