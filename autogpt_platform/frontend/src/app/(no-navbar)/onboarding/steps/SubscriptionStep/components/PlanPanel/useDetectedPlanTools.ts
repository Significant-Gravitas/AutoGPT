import { useGetOnboardingDetectedTools } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import { useState } from "react";
import { detectedToolsPollInterval } from "./helpers";

// The inbox-detected tools the task cards badge, checked on while discovery
// is still running so tools it finds after the plan lands still show.
export function useDetectedPlanTools() {
  const [mountedAt] = useState(() => Date.now());
  const query = useGetOnboardingDetectedTools({
    query: {
      staleTime: 60_000,
      retry: false,
      refetchInterval: (q) =>
        detectedToolsPollInterval(q.state.data, Date.now() - mountedAt),
      select: (response) =>
        response.status === 200 ? response.data.tools : [],
    },
  });
  return query.data ?? [];
}
