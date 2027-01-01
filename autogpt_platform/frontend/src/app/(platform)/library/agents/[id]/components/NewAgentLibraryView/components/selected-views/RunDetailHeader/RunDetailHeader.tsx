"use client";

import { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { useNowSecond } from "@/hooks/useNowSecond";
import { AGENT_LIBRARY_SECTION_PADDING_X } from "../../../helpers";
import { RunStatusBadge } from "../SelectedRunView/components/RunStatusBadge";
import { formatRunDuration, isLiveRun } from "./helpers";
import { FlaskConicalIcon, TimeScheduleIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { isCompletedWithErrors } from "@/lib/run-health";

type Props = {
  agent: LibraryAgent;
  run: GraphExecution | undefined;
  scheduleRecurrence?: string;
  /** The schedule waits for its organization's plan to be renewed. */
  isSchedulePaused?: boolean;
  onSelectRun?: (id: string) => void;
  onClearSelectedRun?: () => void;
};

export function RunDetailHeader({
  agent,
  run,
  scheduleRecurrence,
  isSchedulePaused = false,
}: Props) {
  const isBillingEnabled = useIsBillingEnabled();
  const nowMs = useNowSecond(isLiveRun(run) && Boolean(run?.started_at));
  const durationLabel = run ? formatRunDuration(run, nowMs) : null;

  return (
    <div className={AGENT_LIBRARY_SECTION_PADDING_X}>
      <div className="flex w-full items-center justify-between">
        <div className="flex w-full flex-col gap-0">
          <div className="flex w-full flex-col flex-wrap items-start justify-between gap-1 md:flex-row md:items-center">
            <div className="flex min-w-0 flex-1 flex-col items-start gap-3">
              {run?.status ? (
                <div className="flex items-center gap-2">
                  <RunStatusBadge
                    status={run.status}
                    completedWithErrors={isCompletedWithErrors(run)}
                  />
                  {run.is_dry_run && (
                    <div className="inline-flex items-center gap-1 rounded-md bg-warning-surface p-1 text-warning-foreground">
                      <Icon icon={FlaskConicalIcon} size={16} />
                      <Text variant="small" weight="medium" tone="warning">
                        Simulated
                      </Text>
                    </div>
                  )}
                </div>
              ) : scheduleRecurrence ? (
                <div
                  className={
                    isSchedulePaused
                      ? "inline-flex items-center gap-1 rounded-md bg-surface-hover p-1 text-foreground-secondary"
                      : "inline-flex items-center gap-1 rounded-md bg-warning-surface p-1 text-yellow-foreground"
                  }
                >
                  <Icon icon={TimeScheduleIcon} size={16} />
                  <Text variant="small" weight="medium" tone="inherit">
                    {isSchedulePaused ? "Paused" : "Scheduled"}
                  </Text>
                </div>
              ) : null}
              <Text variant="h2" className="[overflow-wrap:anywhere]">
                {agent.name}
              </Text>
            </div>
          </div>
          {run ? (
            <div className="mt-1 flex flex-wrap items-center gap-2 gap-y-1 text-foreground-subtle">
              <Text variant="small" tone="muted">
                Started{" "}
                {run.started_at ? <RelativeTime date={run.started_at} /> : "—"}
              </Text>
              <span className="mx-1 inline-block text-border-base">|</span>
              <Text variant="small" tone="muted">
                Version: {run.graph_version}
              </Text>
              {run.stats?.node_exec_count !== undefined && (
                <>
                  <span className="mx-1 inline-block text-border-base">|</span>
                  <Text variant="small" tone="muted">
                    Steps: {run.stats.node_exec_count}
                  </Text>
                </>
              )}
              {durationLabel && (
                <>
                  <span className="mx-1 inline-block text-border-base">|</span>
                  <Text variant="small" tone="muted">
                    Duration: {durationLabel}
                  </Text>
                </>
              )}
              {isBillingEnabled && run.stats?.cost !== undefined && (
                <>
                  <span className="mx-1 inline-block text-border-base">|</span>
                  <Text variant="small" tone="muted">
                    Cost: ${(run.stats.cost / 100).toFixed(2)}
                  </Text>
                </>
              )}
            </div>
          ) : scheduleRecurrence ? (
            <Text variant="small" tone="secondary" className="mt-1">
              {scheduleRecurrence}
            </Text>
          ) : null}
        </div>
      </div>
    </div>
  );
}
