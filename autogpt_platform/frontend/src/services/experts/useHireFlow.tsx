import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  useHireExpert,
  useUpdateExpertSoul,
} from "@/services/experts/scoped-mutations";
import { Expert } from "@/app/api/__generated__/models/expert";
import { HireResult } from "@/app/api/__generated__/models/hireResult";
import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  buildVoicePreferences,
  type VoicePickResult,
} from "@/components/organisms/VoicePicker/helpers";
import {
  type ExpertsLabels,
  useExpertsLabels,
} from "@/services/experts/experts-label";
import { trackExperts } from "@/services/experts/experts-analytics";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import { getCopilotExpertHref } from "@/services/org-team/builder";

function celebrate(result: HireResult, labels: ExpertsLabels) {
  toast({
    title: labels.joined(result.expert.name),
    description:
      result.expert.setup_status === "installing"
        ? "Their skills and workflows are installing."
        : undefined,
    variant: "success",
    action: (
      <Button
        as="NextLink"
        href="/experts"
        variant="outline"
        size="small"
        className="border-surface text-foreground-on-color hover:border-surface hover:bg-surface/15 hover:text-foreground-on-color"
      >
        {labels.seeHired}
      </Button>
    ),
  });
}

/** Hiring from the expert page: hire the template, offer a voice pick when
 *  the persona ships writing samples, then celebrate and hand the user to
 *  the expert's first thread. */
export function useHireFlow(expert: Expert | null) {
  const labels = useExpertsLabels();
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
      celebrate(completedHire, labels);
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
      // Re-hiring restores some schedules and leaves others paused. The
      // schedule lists (and the library agents they flip) refresh in the
      // background: the hire has succeeded, so don't hold the voice picker
      // or navigation on those refetches.
      void invalidateAllScheduleQueries(queryClient).catch(() => undefined);
      await invalidateExpertRosterQueries(queryClient);
      pendingCelebrationRef.current = result;
      setHireResult(result);
      if ((expert.voice_samples ?? []).length > 0) {
        setIsVoicePickOpen(true);
        return;
      }
      finish();
    } catch {
      toast({
        title: `Couldn't hire ${expert.name}`,
        description: "Something went wrong. Please try again.",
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
