import { getExpertLimitCode } from "@/services/experts/expert-limit";
import { useCreateRaisedExpert } from "@/services/experts/scoped-mutations";
import type { RaiseResult } from "@/app/api/__generated__/models/raiseResult";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import { getCopilotExpertHref } from "@/services/org-team/builder";
import { usePrivateResourceScope } from "@/services/org-team/private-resource-scope";
import { roleFor } from "./components/CategoryStep/helpers";
import {
  type ExpertsLabels,
  useExpertsLabels,
} from "@/services/experts/experts-label";
import {
  failedAttachmentMessage,
  toRaiseAttachments,
} from "./components/KitStep/helpers";
import {
  clearDraft,
  readDraftSnapshot,
  type RaiseDraft,
  type RaiseKit,
} from "./helpers";

export function useRaiseSubmission(userId: string) {
  const queryClient = useQueryClient();
  const router = useRouter();
  // Where the expert is created, also if another place is open by the time the
  // answer comes.
  const scope = usePrivateResourceScope();
  const { mutateAsync: createRaisedExpert, isPending } = useCreateRaisedExpert(
    undefined,
    undefined,
    scope,
  );
  // The latch survives re-renders so a double click cannot fire two POSTs
  // before `isPending` has flipped; it is released again on failure so the
  // user can retry.
  const submitLatch = useRef(false);
  const labels = useExpertsLabels();
  const [isLocked, setIsLocked] = useState(false);

  async function finish(draft: RaiseDraft, kit: RaiseKit) {
    if (submitLatch.current) return;
    submitLatch.current = true;
    setIsLocked(true);
    const draftSnapshot = readDraftSnapshot();
    const activeUserId = useAuthStore.getState().user?.id;
    let accountChanged = false;
    const stopWatchingAccount = useAuthStore.subscribe(({ user }) => {
      if (user?.id !== activeUserId) accountChanged = true;
    });
    try {
      const response = await createRaisedExpert({
        data: {
          name: draft.name,
          role: draft.legacyRole ?? roleFor(draft.category),
          job_title: draft.jobTitle || null,
          color: draft.color,
          avatar_url: draft.avatarUrl || null,
          about: draft.about || null,
          voice_preferences: draft.voicePreferences || null,
          weekly_budget: kit.weeklyBudget,
          attachments: toRaiseAttachments(kit.attachments),
        },
      });
      clearDraft(userId, draftSnapshot);
      if (accountChanged) return;
      const result = response.data as RaiseResult;
      if (result.failed_attachments?.length) {
        toast({
          title: `Created ${draft.name || "your expert"}, but some tools didn't attach`,
          description: failedAttachmentMessage(
            result.failed_attachments,
            kit.attachments,
          ),
        });
      }
      // The copilot page only fires the kickoff for an expert it finds in the
      // roster, and the sidebar keeps that roster cached, so refresh it before
      // handing over or the new expert is treated as unknown and the kickoff
      // param is dropped.
      await invalidateExpertRosterQueries(queryClient);
      if (accountChanged) return;
      // kickoff=1 has the expert open the thread itself: introduce who it is,
      // say what it can take on, and start or ask for its first job.
      router.push(
        getCopilotExpertHref(
          result.expert.id,
          result.expert.organization_id ?? null,
          result.expert.team_id ?? null,
          true,
        ),
      );
    } catch (error) {
      submitLatch.current = false;
      setIsLocked(false);
      if (!accountChanged)
        reportFailure(error, draft.name, labels, scope.organizationId);
    } finally {
      stopWatchingAccount();
      if (accountChanged) {
        submitLatch.current = false;
        setIsLocked(false);
      }
    }
  }

  return { finish, isSubmitting: isPending || isLocked };
}

function reportFailure(
  error: unknown,
  name: string,
  labels: ExpertsLabels,
  organizationId: string | null,
) {
  if (error instanceof ApiError && error.status === 409) {
    if (getExpertLimitCode(error.response) === "raised_expert_lifetime_limit") {
      toast({
        title: "Expert creation limit reached",
        description:
          "This account has reached its lifetime limit for created Experts. Contact support if you need more capacity.",
        variant: "destructive",
      });
      return;
    }
    toast({
      title: labels.limitTitle,
      description: labels.limitDetail,
      variant: "destructive",
    });
    return;
  }
  const title = `Couldn't create ${name || "your expert"}`;
  // The plan stopped while they answered.
  if (
    toastIfPlanRequired(
      error,
      `${title}. Your answers are kept.`,
      organizationId,
    )
  )
    return;
  toast({
    title,
    description:
      error instanceof ApiError && [400, 422, 503].includes(error.status)
        ? error.message
        : "Something went wrong. Please try again.",
    variant: "destructive",
  });
}
