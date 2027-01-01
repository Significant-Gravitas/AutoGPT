"use client";

import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Badge } from "@/components/atoms/Badge/Badge";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { IconWrapper } from "./IconWrapper";
import { ScheduleActionsDropdown } from "./ScheduleActionsDropdown";
import { SidebarItemCard } from "./SidebarItemCard";
import { TimeScheduleIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { useOrgWork } from "@/services/org-team/useOrgWork";

interface Props {
  schedule: GraphExecutionJobInfo;
  agent: LibraryAgent;
  selected?: boolean;
  onClick?: () => void;
  onDeleted?: () => void;
  onRunCreated?: (runID: string) => void;
}

export function ScheduleListItem({
  schedule,
  agent,
  selected,
  onClick,
  onDeleted,
  onRunCreated,
}: Props) {
  const { user } = useAuth();
  const { offReason } = useOrgWork(
    schedule.organization_id ?? agent.organization_id ?? null,
  );

  return (
    <SidebarItemCard
      title={schedule.name}
      description={
        offReason ? (
          "Paused"
        ) : (
          <span className="flex flex-wrap items-center gap-1">
            {schedule.skipped_runs && (
              <Badge variant="warning" size="small">
                Skipping runs
              </Badge>
            )}
            <RelativeTime date={schedule.next_run_time} />
          </span>
        )
      }
      descriptionTitle={
        offReason ?? new Date(schedule.next_run_time).toString()
      }
      onClick={onClick}
      selected={selected}
      icon={
        <IconWrapper
          className={
            offReason
              ? "border-surface-muted bg-surface-hover text-foreground-secondary"
              : "border-surface-muted bg-warning-surface text-yellow-foreground"
          }
        >
          <Icon icon={TimeScheduleIcon} size={16} />
        </IconWrapper>
      }
      actions={
        <ScheduleActionsDropdown
          agent={agent}
          schedule={schedule}
          canDelete={schedule.user_id === user?.id}
          onDeleted={onDeleted}
          onRunCreated={onRunCreated}
        />
      }
      testID={`library-schedule-item-${schedule.id}`}
    />
  );
}
