import {
  useArchiveTeamExpert,
  useHireTeamExpert,
  usePauseTeamExpert,
  useResumeTeamExpert,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  forgetFiredTeamExpert,
  invalidateTeamExpert,
} from "./invalidate-team-experts";
import { isPausedByBudget, sayWhoPaused } from "./pause-words";

interface Options {
  /** Its own page has nothing left to show then. */
  onFired?: () => void;
}

/** What a person may do to one of a team's experts. */
export function useTeamExpertActions(
  expert: TeamExpert,
  { onFired }: Options = {},
) {
  const queryClient = useQueryClient();
  const [isFireOpen, setIsFireOpen] = useState(false);
  const [isBudgetOpen, setIsBudgetOpen] = useState(false);
  const [isResumeOpen, setIsResumeOpen] = useState(false);
  const place = { orgId: expert.organization_id, wsId: expert.team_id };
  const target = { ...place, expertId: expert.id };
  const request = getTenantRequestInit(expert.organization_id, null);

  function change(whatFailed: string, refetchType?: "none") {
    return {
      request,
      mutation: {
        onError: (error: unknown) => {
          toast({
            title: `Could not ${whatFailed} ${expert.name}`,
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive" as const,
          });
        },
        // Also after a failure: somebody else may have done it already.
        onSettled: () => invalidateTeamExpert(queryClient, expert, refetchType),
      },
    };
  }

  function finishFiring() {
    setIsFireOpen(false);
    toast({ title: `${expert.name} was fired` });
    onFired?.();
  }

  const pause = usePauseTeamExpert(change("pause"));
  const resume = useResumeTeamExpert(change("resume"));
  const fire = change("fire", "none");

  function resumeNow() {
    resume.mutate(target, {
      onSuccess: () => {
        setIsResumeOpen(false);
        toast({ title: "Resumed" });
      },
    });
  }

  const archive = useArchiveTeamExpert({
    request,
    mutation: {
      ...fire.mutation,
      // Here, not where it is called: these run even when the page was replaced
      // meanwhile.
      onSuccess: () => {
        finishFiring();
        forgetFiredTeamExpert(queryClient, expert);
      },
      // The lists are read again, and nobody waits for it.
      onSettled: () => {
        void fire.mutation.onSettled();
      },
    },
  });
  // Hiring the same expert again retries what didn't install.
  const setup = useHireTeamExpert(change("set up"));

  return {
    pause: () =>
      pause.mutate(target, {
        onSuccess: () => {
          toast({
            title: `${expert.name} is paused`,
            description: "Work already running goes on.",
          });
        },
      }),
    // After a pause that somebody wanted it asks first.
    resume: () =>
      isPausedByBudget(expert.pause) ? resumeNow() : setIsResumeOpen(true),
    resumeQuestion: {
      whoPausedIt: sayWhoPaused(expert.pause),
      isOpen: isResumeOpen,
      isPending: resume.isPending,
      onOpenChange: setIsResumeOpen,
      onResume: resumeNow,
    },
    isChanging: pause.isPending || resume.isPending,
    retrySetup: () => {
      if (!expert.source_template_id) return;
      setup.mutate({
        ...place,
        data: { template_id: expert.source_template_id },
      });
    },
    isRetryingSetup: setup.isPending,
    isBudgetOpen,
    openBudget: () => setIsBudgetOpen(true),
    closeBudget: () => setIsBudgetOpen(false),
    isFireOpen,
    openFire: () => setIsFireOpen(true),
    closeFire: () => setIsFireOpen(false),
    isFiring: archive.isPending,
    fire: () => archive.mutate(target),
  };
}

export type TeamExpertActions = ReturnType<typeof useTeamExpertActions>;
