"use client";

import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { cn } from "@/lib/utils";
import Link from "next/link";
import type { ReactNode } from "react";
import { useGraphScheduleListItem } from "./useGraphScheduleListItem";
import {
  Calendar03Icon,
  Delete02Icon,
  EyeIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  schedule: GraphExecutionJobInfo;
  canDelete?: boolean;
  /** Extra action rendered before View/Delete — lets callers that know the
   *  schedule's graph plug in an edit affordance without coupling this
   *  shared row to a feature-specific modal. */
  editAction?: ReactNode;
  /** Layout overrides for narrow containers (e.g. drawers) where the
   *  side-by-side sm layout would crush the text column. */
  className?: string;
  /** Tint override for the leading icon tile, e.g. an expert's accent. */
  iconClassName?: string;
  /** `xs` gives the View/Delete buttons the compact, squarer look. */
  actionSize?: "small" | "xs";
  /** `body-md` inside a profile tab, whose copy reads at 15px. */
  textSize?: "body" | "body-md";
}

export function GraphScheduleListItem({
  schedule,
  canDelete = true,
  editAction,
  className,
  iconClassName,
  actionSize = "small",
  textSize = "body",
}: Props) {
  const {
    nextRunLabel,
    nextRunValue,
    nextRunTitle,
    recurrenceLabel,
    agentLabel,
    agentHref,
    isDeleteOpen,
    openDelete,
    closeDelete,
    isDeleting,
    handleDelete,
    isViewOpen,
    openView,
    closeView,
  } = useGraphScheduleListItem({ schedule });

  return (
    <div
      className={cn(
        "flex w-full flex-col gap-3 rounded-lg border border-border-base bg-surface p-3 sm:flex-row sm:items-center sm:justify-between",
        className,
      )}
      data-testid="schedule-row"
      data-schedule-id={schedule.id}
      data-schedule-kind="graph"
    >
      <Link
        href={agentHref}
        className="flex min-w-0 flex-1 items-start gap-3 hover:opacity-80"
        data-testid="schedule-open-agent"
      >
        <div
          className={cn(
            "flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-md border border-separator bg-success-surface",
            iconClassName,
          )}
        >
          <Icon
            icon={Calendar03Icon}
            size={18}
            tone={iconClassName ? "inherit" : "success-strong"}
          />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <Text
            variant={textSize === "body-md" ? "body-md" : "body"}
            weight="medium"
            className="block w-full truncate text-ellipsis"
          >
            {agentLabel}
          </Text>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <Text variant="small" tone="muted" title={nextRunTitle}>
              {nextRunLabel}
            </Text>
            <span className="text-foreground-disabled">•</span>
            <Text variant="small" tone="muted">
              {recurrenceLabel}
            </Text>
            <span className="text-foreground-disabled">•</span>
            <span
              className="flex rounded-md bg-success-surface px-2 py-0.5"
              data-testid="schedule-kind-badge"
            >
              <Text variant="small" leading="4" as="span" tone="success-strong">
                Workflow run
              </Text>
            </span>
          </div>
        </div>
      </Link>

      <div className="flex flex-shrink-0 items-center gap-2">
        {editAction}
        <Button
          variant="secondary"
          size={actionSize}
          shape={actionSize === "xs" ? "sharp" : undefined}
          onClick={openView}
          data-testid="schedule-view-button"
          aria-label="View schedule"
        >
          <Icon icon={EyeIcon} className="mr-1 h-4 w-4" />
          View
        </Button>
        {canDelete && (
          <Button
            variant="secondary"
            size={actionSize}
            shape={actionSize === "xs" ? "sharp" : undefined}
            onClick={openDelete}
            data-testid="schedule-delete-button"
            aria-label="Delete schedule"
          >
            <Icon icon={Delete02Icon} className="mr-1 h-4 w-4" />
            Delete
          </Button>
        )}
      </div>

      <Dialog
        controlled={{ isOpen: isViewOpen, set: closeView }}
        styling={{ maxWidth: "26rem" }}
        title="Scheduled workflow run"
      >
        <Dialog.Content>
          <div className="flex flex-col gap-5">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-xl border border-success/20 bg-success-surface">
                <Icon icon={Calendar03Icon} size={20} tone="success-strong" />
              </div>
              <div className="min-w-0">
                <Text variant="body" weight="medium" className="truncate">
                  {agentLabel}
                </Text>
                <Text variant="small" tone="muted">
                  Recurring workflow run
                </Text>
              </div>
            </div>
            <dl className="divide-y divide-separator overflow-hidden rounded-xl border border-border-base/80 bg-surface-muted/60">
              <ScheduleMetaRow
                label="Next run"
                value={nextRunValue}
                title={nextRunTitle}
              />
              <ScheduleMetaRow label="Repeats" value={recurrenceLabel} />
              <ScheduleMetaRow label="Schedule name" value={schedule.name} />
              <ScheduleMetaRow
                label="Workflow"
                value={`${schedule.graph_id} · v${schedule.graph_version}`}
                mono
              />
            </dl>
          </div>
        </Dialog.Content>
      </Dialog>

      <Dialog
        controlled={{ isOpen: isDeleteOpen, set: closeDelete }}
        styling={{ maxWidth: "32rem" }}
        title="Delete scheduled workflow run"
      >
        <Dialog.Content>
          <div className="flex flex-col gap-4">
            <Text variant="large">
              Delete this scheduled workflow run? The workflow will stop running
              on this schedule and you can recreate it from the builder if
              needed.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                disabled={isDeleting}
                onClick={() => closeDelete(false)}
              >
                Keep it
              </Button>
              <Button
                variant="destructive"
                onClick={handleDelete}
                loading={isDeleting}
                data-testid="schedule-confirm-delete"
              >
                Yes, delete
              </Button>
            </Dialog.Footer>
          </div>
        </Dialog.Content>
      </Dialog>
    </div>
  );
}

function ScheduleMetaRow({
  label,
  value,
  title,
  mono,
}: {
  label: string;
  value: string;
  title?: string;
  mono?: boolean;
}) {
  return (
    <div className="flex items-baseline justify-between gap-6 px-4 py-2.5">
      <dt className="flex-shrink-0 text-body-sm leading-inherit text-foreground-tertiary">
        {label}
      </dt>
      <Text
        as="dd"
        variant={mono ? "small" : "body-sm"}
        mono={mono}
        weight={mono ? undefined : "medium"}
        leading={mono ? "4" : "inherit"}
        tracking={mono ? "tight" : undefined}
        tone={mono ? "secondary" : "emphasis"}
        className="min-w-0 truncate text-right"
        title={title ?? value}
      >
        {value}
      </Text>
    </div>
  );
}
