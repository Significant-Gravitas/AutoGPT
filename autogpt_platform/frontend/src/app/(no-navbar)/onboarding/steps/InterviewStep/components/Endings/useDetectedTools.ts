"use client";

import {
  getGetBrainDumpRecommendedProvidersQueryKey,
  getGetOnboardingDetectedToolsQueryKey,
  useDismissOnboardingDetectedTool,
  useGetOnboardingDetectedTools,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import { ConnectToolsEvent } from "@/services/analytics/posthog-events";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

const POLL_INTERVAL_MS = 4_000;
const MAX_POLLS = 15;

export function useDetectedTools() {
  const queryClient = useQueryClient();
  const [dismissedSlugs, setDismissedSlugs] = useState<string[]>([]);

  const query = useGetOnboardingDetectedTools({
    query: {
      staleTime: 30_000,
      retry: false,
      refetchInterval: (q) => {
        const response = q.state.data;
        if (response && (response.status !== 200 || response.data.ready)) {
          return false;
        }
        const attempts = q.state.dataUpdateCount + q.state.errorUpdateCount;
        return attempts > MAX_POLLS ? false : POLL_INTERVAL_MS;
      },
      select: (response) => (response.status === 200 ? response.data : null),
    },
  });

  const dismissMutation = useDismissOnboardingDetectedTool({
    mutation: {
      onSuccess: () => {
        queryClient.invalidateQueries({
          queryKey: getGetOnboardingDetectedToolsQueryKey(),
        });
        queryClient.invalidateQueries({
          queryKey: getGetBrainDumpRecommendedProvidersQueryKey(),
        });
      },
    },
  });

  const mailProvider = query.data?.mail_provider ?? null;
  const tools = (query.data?.tools ?? []).filter(
    (tool) => !dismissedSlugs.includes(tool.slug),
  );

  function restore(slug: string) {
    setDismissedSlugs((current) => current.filter((item) => item !== slug));
  }

  function dismiss(slug: string) {
    if (dismissedSlugs.includes(slug)) return;
    const remainingCount = Math.max(0, tools.length - 1);
    setDismissedSlugs((current) => [...current, slug]);
    capturePostHogEvent(ConnectToolsEvent.DETECTED_TOOL_DISMISSED, {
      surface: "interview_panel",
      mail_provider: mailProvider,
      remaining_count: remainingCount,
    });
    dismissMutation.mutate(
      { slug },
      {
        onSuccess: (response) => {
          if (response.status !== 200 || !response.data.dismissed) {
            restore(slug);
          }
        },
        onError: () => restore(slug),
      },
    );
  }

  return {
    tools,
    mailProvider,
    dismiss,
  };
}
