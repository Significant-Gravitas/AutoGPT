"use client";

import { PanelError } from "../PanelError";
import { PanelViewHeader } from "../PanelStack/PanelViewHeader";
import type { RunRef } from "./helpers";
import { RunDetailBody } from "./RunDetailBody";
import { RunDetailSkeleton } from "./RunDetailSkeleton";
import { useRunDetail } from "./useRunDetail";

interface Props {
  run: RunRef;
  onBack: () => void;
}

/** One run, opened in the panel: how it went, when, what went in and what
 *  came out. The same view from a profile and from the Activity tab. */
export function RunDetailView({ run, onBack }: Props) {
  const { agent, graphId, isLoading, isError, retry } = useRunDetail(run);

  return (
    <div className="flex flex-col gap-4 pt-2">
      <PanelViewHeader title={agent?.name ?? run.name} onBack={onBack} />
      {graphId ? (
        <RunDetailBody
          graphId={graphId}
          executionId={run.executionId}
          agent={agent}
        />
      ) : isLoading ? (
        <RunDetailSkeleton />
      ) : (
        isError && (
          <PanelError message="Couldn't load this run." onRetry={retry} />
        )
      )}
    </div>
  );
}
