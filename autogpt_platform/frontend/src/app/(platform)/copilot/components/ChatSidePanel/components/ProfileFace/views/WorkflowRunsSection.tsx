"use client";

import { useGetV1ListGraphExecutions } from "@/app/api/__generated__/endpoints/graphs/graphs";
import { okData } from "@/app/api/helpers";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { getRunStatusInfo } from "@/components/molecules/RunStatusBadge/RunStatusBadge";
import { StackSection } from "../../../../WorkspaceFileCards/components/StackSection";
import { formatRunTime, type RunRef } from "../../RunDetail/helpers";
import { RunRows } from "../../RunDetail/RunRows";

const RECENT_RUNS = 10;

interface Props {
  graphId: string;
  libraryAgentId: string | null;
  name: string;
  onOpenRun: (run: RunRef) => void;
}

/** This workflow's latest runs, newest first, each opening in the panel. */
export function WorkflowRunsSection({
  graphId,
  libraryAgentId,
  name,
  onOpenRun,
}: Props) {
  const { data: runs = [], isLoading } = useGetV1ListGraphExecutions(
    graphId,
    { page: 1, page_size: RECENT_RUNS },
    { query: { select: (res) => okData(res)?.executions ?? [] } },
  );

  return (
    <StackSection title="Recent runs" plain>
      {isLoading ? (
        <Skeleton className="h-24 w-full rounded-2xl" />
      ) : runs.length === 0 ? (
        <Text variant="body" tone="muted" className="px-1">
          No runs yet.
        </Text>
      ) : (
        <RunRows
          runs={runs.map((run) => ({
            key: run.id,
            title:
              formatRunTime(run.started_at) ??
              getRunStatusInfo(run.status).label,
            detail: getRunStatusInfo(run.status).label,
            status: run.status,
            onSelect: () =>
              onOpenRun({
                executionId: run.id,
                graphId,
                libraryAgentId,
                name,
              }),
          }))}
        />
      )}
    </StackSection>
  );
}
