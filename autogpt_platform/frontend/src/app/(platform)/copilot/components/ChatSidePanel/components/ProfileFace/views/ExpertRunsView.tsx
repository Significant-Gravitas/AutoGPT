"use client";

import type { ExpertRun } from "@/app/api/__generated__/models/expertRun";
import { Text } from "@/components/atoms/Text/Text";
import { getRunStatusInfo } from "@/components/molecules/RunStatusBadge/RunStatusBadge";
import { PanelError } from "../../PanelError";
import { PanelViewHeader } from "../../PanelStack/PanelViewHeader";
import { formatRunTime, type RunRef } from "../../RunDetail/helpers";
import { RunRows } from "../../RunDetail/RunRows";

interface Props {
  runs: ExpertRun[];
  onBack: () => void;
  onOpenRun: (run: RunRef) => void;
  /** Set when the runs failed to load: reads them again. */
  onRetry?: () => unknown;
}

/** The expert's latest runs across all their workflows. */
export function ExpertRunsView({ runs, onBack, onOpenRun, onRetry }: Props) {
  return (
    <div className="flex flex-col gap-4 pt-2">
      <PanelViewHeader
        title="Runs"
        count={onRetry ? undefined : runs.length}
        onBack={onBack}
      />
      {onRetry ? (
        <PanelError message="Couldn't load runs." onRetry={onRetry} />
      ) : runs.length === 0 ? (
        <Text variant="body" tone="muted" className="px-1 py-6 text-center">
          No runs yet.
        </Text>
      ) : (
        <RunRows
          runs={runs.map((run) => {
            const status = getRunStatusInfo(run.status).label;
            const started = formatRunTime(run.started_at);
            return {
              key: run.execution_id,
              title: run.agent_name || "Workflow run",
              detail: started ? `${status} · ${started}` : status,
              status: run.status,
              onSelect: () =>
                onOpenRun({
                  executionId: run.execution_id,
                  graphId: run.graph_id,
                  libraryAgentId: run.library_agent_id,
                  name: run.agent_name || "Workflow run",
                }),
            };
          })}
        />
      )}
    </div>
  );
}
