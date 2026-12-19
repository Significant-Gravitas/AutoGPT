"use client";

import {
  getGetExperimentsGetExperimentAssignmentQueryKey,
  useGetExperimentsGetExperimentAssignment,
} from "@/app/api/__generated__/endpoints/experiments/experiments";
import type { Experiment } from "@/app/api/__generated__/models/experiment";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import { environment } from "@/services/environment";
import { useEffect } from "react";

/**
 * The A/B/C arm the backend assigned this user, fixed on first read.
 *
 * The backend buckets the user by id and stores the arm, so it is the same on
 * every page load whether or not analytics consent lets the browser identify
 * them. `variant` is the arm key, or `null` when the user is not enrolled, not
 * signed in, or the read failed. `isResolved` is false while the arm loads, or
 * while `enabled` holds the read: render the control experience and hold
 * one-shot side effects until it flips. `isError` tells a read that failed
 * from one that found the user not enrolled.
 *
 * Reading the arm enrols the user, so pass `enabled: false` until the arm is
 * wanted.
 */
// Keyed by user, so a sign-in never reads the previous user's arm.
export function experimentQueryKey(
  experiment: Experiment,
  userID: string | null,
) {
  return [
    ...getGetExperimentsGetExperimentAssignmentQueryKey(experiment),
    userID,
  ] as const;
}

export function useExperiment(
  experiment: Experiment,
  { enabled = true }: { enabled?: boolean } = {},
) {
  const userID = useAuthStore((state) => state.user?.id ?? null);
  const isUserLoading = useAuthStore((state) => state.isUserLoading);
  const { data, isPending, isError } = useGetExperimentsGetExperimentAssignment(
    experiment,
    {
      query: {
        queryKey: experimentQueryKey(experiment, userID),
        enabled: enabled && userID !== null,
        staleTime: Infinity,
        select: (response) => ({
          isRead: response.status === 200,
          assignment: response.status === 200 ? response.data : null,
        }),
      },
    },
  );
  const variant = data?.assignment?.variant ?? null;

  useReportExposure({ experiment, variant, userID });

  return {
    variant,
    isResolved: !isUserLoading && (userID === null || (enabled && !isPending)),
    isError: userID !== null && (isError || data?.isRead === false),
  };
}

interface ExposureArgs {
  experiment: Experiment;
  variant: string | null;
  userID: string | null;
}

// Counted by PostHog's experiment results. Held until PostHog captures, and sent
// once per user per tab, so a remount bills no second event.
function useReportExposure({ experiment, variant, userID }: ExposureArgs) {
  useEffect(() => {
    if (!variant || !environment.isPostHogEnabled()) return;
    capturePostHogEvent(
      "$feature_flag_called",
      { $feature_flag: experiment, $feature_flag_response: variant },
      { oncePerTabKey: `posthog_exposure_${experiment}_${variant}_${userID}` },
    );
  }, [experiment, variant, userID]);
}
