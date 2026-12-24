import {
  getBrainDumpPlan,
  getGetBrainDumpSuggestedTasksQueryKey,
  hireBrainDumpPlan,
  useGetBrainDumpPlan,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { PlanResponse } from "@/app/api/__generated__/models/planResponse";
import { useStableCallback } from "@/hooks/useStableCallback";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useOrgTeamStore } from "@/services/org-team/store";
import * as Sentry from "@sentry/nextjs";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useOnboardingWizardStore } from "../store";
import { whenSkipSettled } from "./BrainDumpStep/useBrainDumpStep";
import {
  HIRE_MAX_WAIT_MS,
  hireTimeLeft,
  hireUntilAnswered,
  sendMarked,
  toastHireFailed,
} from "./plan-hire-helpers";
import {
  joinNames,
  PLAN_MAX_WAIT_MS,
  PLAN_POLL_MS,
  planAnsweredSince,
  readShownPlan,
} from "./SubscriptionStep/components/PlanPanel/helpers";

// With no plan shown, how long the hire waits for the pipeline's: the hire
// settles the plan, so an early one loses the brain dump's. While its tasks
// are still being written the wait runs to PLAN_MAX_WAIT_MS, as on the plan
// step: settling then would keep the role plan and drop them for good.
const PLAN_WAIT_MS = 10_000;
// How long the hire waits for the workspace to open before it goes out as
// things stand, so a lookup that never answers can't hold the screen.
const WORKSPACE_MAX_WAIT_MS = 10_000;

// Hires the plan's team once the trial (or the plan, without a paywall) is
// confirmed. Never before: a user who leaves Stripe hires nobody.
export function usePlanHire({ enabled }: { enabled: boolean }) {
  const userID = useOnboardingWizardStore((s) => s.userID);
  const queryClient = useQueryClient();
  const [mountedAt] = useState(() => Date.now());
  // A refresh mid-hire: the first call is still going on the server, so the
  // screen waits out what is left of its time before sending a second.
  const [resumedFor] = useState(() => hireTimeLeft(userID));
  const [settled, setSettled] = useState(false);
  const [sentAt, setSentAt] = useState<number | null>(null);
  const sent = useRef(false);
  const plan = usePlanToHire({ enabled, since: mountedAt });
  const names = plan.team.map((expert) => expert.name);
  const expertsLabels = useExpertsLabels();
  const workspace = useWorkspaceGate(enabled);

  const hire = useStableCallback(async () => {
    try {
      const response = await hireUntilAnswered(
        (signal) => sendMarked(userID, () => hireBrainDumpPlan({ signal })),
        // From when it goes out: the wait for the plan, or a re-ask with the
        // bar's time nearly spent, must not use up its tries.
        Date.now(),
      );
      const failed = response.data.failed ?? [];
      if (failed.length > 0) {
        toastHireFailed(
          failed.map((e) => e.name),
          expertsLabels.hireFailed,
        );
      }
    } catch (error) {
      Sentry.captureException(error, { tags: { context: "plan-hire" } });
      // After a refresh the first call may well have hired them: failing to
      // ask says nothing about how it went.
      if (resumedFor === null) toastHireFailed(names, expertsLabels.hireFailed);
    } finally {
      // So Home's recipient picker and task owners see the new team, even
      // when a slow hire lands after Home has read them. Whatever the answer:
      // one lost on its way back may still have hired them.
      await Promise.all([
        invalidateExpertRosterQueries(queryClient),
        queryClient.invalidateQueries({
          queryKey: getGetBrainDumpSuggestedTasksQueryKey(),
        }),
      ]).catch(() => undefined);
      setSettled(true);
    }
  });

  // Its time up, ask how the first call went: the hire is idempotent, so this
  // does the hire if that call was lost, and its answer is what refreshes Home
  // and says who did not join.
  useEffect(() => {
    if (!enabled || !workspace.isOpen || resumedFor === null) return;
    const timer = setTimeout(() => void hire(), resumedFor);
    return () => clearTimeout(timer);
  }, [enabled, workspace.isOpen, resumedFor, hire]);

  useEffect(() => {
    if (
      !enabled ||
      !workspace.isOpen ||
      resumedFor !== null ||
      !plan.isKnown ||
      sent.current
    ) {
      return;
    }
    sent.current = true;
    setSentAt(Date.now());
    void hire();
  }, [enabled, workspace.isOpen, resumedFor, plan.isKnown, hire]);

  // How long after mounting the bar holds for the hire. Leaving this screen
  // before the hire goes out means it never does, and the waits for the plan
  // and the workspace have their own limits, so until then the bar has none.
  // A resumed hire's time runs from when the workspace opened, when its
  // re-ask could first be scheduled.
  const startedAt = resumedFor === null ? sentAt : workspace.openedAt;
  const startedAfter = startedAt === null ? Infinity : startedAt - mountedAt;

  return {
    label: names.length > 0 ? `Hiring ${joinNames(names)}` : null,
    isSettled: !enabled || settled,
    maxWaitMs: startedAfter + HIRE_MAX_WAIT_MS,
  };
}

// The team joins the organization the hire names, so the hire waits for the
// workspace to open: on a device with nothing saved, a company's member's
// opens a moment after the page does. Past WORKSPACE_MAX_WAIT_MS it counts as
// open, and the hire goes out as things stand.
function useWorkspaceGate(enabled: boolean) {
  const [openedAt, setOpenedAt] = useState<number | null>(() =>
    useOrgTeamStore.getState().isLoaded ? Date.now() : null,
  );
  const isOpen = openedAt !== null;

  useEffect(() => {
    if (!enabled || isOpen) return;
    function open() {
      setOpenedAt((at) => at ?? Date.now());
    }
    function openIfLoaded() {
      if (useOrgTeamStore.getState().isLoaded) open();
    }
    const unsubscribe = useOrgTeamStore.subscribe(openIfLoaded);
    // In case it opened between the first render and this subscription.
    const check = setTimeout(openIfLoaded, 0);
    const ceiling = setTimeout(open, WORKSPACE_MAX_WAIT_MS);
    return () => {
      unsubscribe();
      clearTimeout(check);
      clearTimeout(ceiling);
    };
  }, [enabled, isOpen]);

  return { isOpen, openedAt };
}

// The plan whose team the server hires. One the plan step showed is it (only
// a stored plan is remembered); otherwise wait a while for the pipeline's.
function usePlanToHire({
  enabled,
  since,
}: {
  enabled: boolean;
  since: number;
}) {
  const userID = useOnboardingWizardStore((s) => s.userID);
  const [shown] = useState(() => readShownPlan(userID));
  const [isWaitOver, setIsWaitOver] = useState(false);
  const [isMaxWaitOver, setIsMaxWaitOver] = useState(false);
  const isWaiting = enabled && !shown;

  function hasWaitEnded(latest: PlanResponse | null) {
    return isMaxWaitOver || (isWaitOver && !isWritingTasks(latest));
  }

  const query = useGetBrainDumpPlan({
    query: {
      enabled: isWaiting,
      // A skip still on its way would leave the server answering for the
      // take before it.
      queryFn: async ({ signal }) => {
        await whenSkipSettled();
        return getBrainDumpPlan({ signal });
      },
      refetchOnMount: "always",
      refetchInterval: (q) => {
        const latest = planAnsweredSince(q.state, since);
        return latest?.ready || hasWaitEnded(latest) ? false : PLAN_POLL_MS;
      },
    },
  });
  const answer = planAnsweredSince(query, since);
  const ready = shown ?? (answer?.ready ? answer : null);

  useEffect(() => {
    if (!isWaiting) return;
    const timer = setTimeout(() => setIsWaitOver(true), PLAN_WAIT_MS);
    const maxTimer = setTimeout(() => setIsMaxWaitOver(true), PLAN_MAX_WAIT_MS);
    return () => {
      clearTimeout(timer);
      clearTimeout(maxTimer);
    };
  }, [isWaiting]);

  return {
    team: ready?.team ?? [],
    isKnown: Boolean(ready) || hasWaitEnded(answer),
  };
}

function isWritingTasks(plan: PlanResponse | null) {
  return Boolean(plan?.progress && !plan.progress.tasks_written);
}
