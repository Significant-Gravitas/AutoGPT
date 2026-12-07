"use client";

import {
  useGetV2GetLibraryAgent,
  useGetV2GetLibraryAgentByGraphId,
} from "@/app/api/__generated__/endpoints/library/library";
import { okData } from "@/app/api/helpers";
import type { RunRef } from "./helpers";

/** The run's workflow, from whichever id the run came with. Its graph id is
 *  what the execution itself is read by. */
export function useRunDetail(run: RunRef) {
  const byLibraryId = useGetV2GetLibraryAgent(run.libraryAgentId ?? "", {
    query: { enabled: !!run.libraryAgentId, select: okData },
  });
  const byGraphId = useGetV2GetLibraryAgentByGraphId(
    run.graphId ?? "",
    undefined,
    {
      query: {
        enabled: !run.libraryAgentId && !!run.graphId,
        select: okData,
      },
    },
  );
  const query = run.libraryAgentId ? byLibraryId : byGraphId;
  const agent = query.data ?? null;

  return {
    agent,
    graphId: run.graphId ?? agent?.graph_id ?? null,
    isLoading: query.isLoading,
    isError: query.isError || (query.isFetched && !agent),
    retry: query.refetch,
  };
}
