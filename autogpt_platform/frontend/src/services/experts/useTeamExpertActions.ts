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
  invalidateTeamExpert,
  invalidateTeamExpertLists,
} from "./invalidate-team-experts";
import { useResumeQuestion } from "./useResumeQuestion";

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
  const place = { orgId: expert.organization_id, wsId: expert.team_id };
  const target = { ...place, expertId: expert.id };
  const request = getTenantRequestInit(expert.organization_id, null);

  function change(
    whatFailed: string,
    invalidate:
      | typeof invalidateTeamExpertLists
      | typeof invalidateTeamExpert = invalidateTeamExpert,
  ) {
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
        onSettled: () => invalidate(queryClient, expert),
      },
    };
  }

  const pause = usePauseTeamExpert(change("pause"));
  const resume = useResumeTeamExpert(change("resume"));
  const resumeQuestion = useResumeQuestion({
    expertID: expert.id,
    isPending: resume.isPending,
    resume: () =>
      resume.mutateAsync(target).then(
        () => {
          toast({ title: "Resumed" });
          return true;
        },
        () => false,
      ),
  });
  const archive = useArchiveTeamExpert(
    change("fire", invalidateTeamExpertLists),
  );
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
    resume: () => void resumeQuestion.press(),
    resumeQuestion: resumeQuestion.question,
    isChanging: pause.isPending || resume.isPending || resumeQuestion.isReading,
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
    fire: () =>
      archive.mutate(target, {
        onSuccess: () => {
          setIsFireOpen(false);
          toast({ title: `${expert.name} was fired` });
          onFired?.();
        },
      }),
  };
}

export type TeamExpertActions = ReturnType<typeof useTeamExpertActions>;
