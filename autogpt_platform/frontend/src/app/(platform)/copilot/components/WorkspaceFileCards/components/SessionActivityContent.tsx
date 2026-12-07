"use client";

import { ClockIcon, RepeatIcon } from "@hugeicons/core-free-icons";
import Link from "next/link";
import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Icon } from "@/components/atoms/Icon/Icon";
import { formatWhen } from "../../ToolChain/resultHelpers";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import {
  canOpenSessionRun,
  getScheduleDetail,
  type SessionRun,
  type SessionSchedule,
} from "../helpers";
import { cn } from "@/lib/utils";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { getRunStatusDisplay } from "../runStatus";

const LIST =
  "grid max-h-72 gap-0.5 overflow-y-auto scrollbar-thin scrollbar-track-transparent scrollbar-thumb-surface-active";

/** Runs this chat triggered. Chrome-free (the section title lives outside the
 *  card) so the floating stack and the popover can each frame it. */
export function RunsList({
  runs,
  onOpenRun,
}: {
  runs: SessionRun[];
  /** Opens a run in place; rows without the ids to open it keep their link. */
  onOpenRun?: (run: SessionRun) => void;
}) {
  return (
    <div className={LIST}>
      {runs.map((run) => (
        <RunRow key={run.executionId} run={run} onOpenRun={onOpenRun} />
      ))}
    </div>
  );
}

/** Schedules this chat created. */
export function SchedulesList({ schedules }: { schedules: SessionSchedule[] }) {
  return (
    <div className={LIST}>
      {schedules.map((schedule) => (
        <ScheduleRow key={schedule.scheduleId} schedule={schedule} />
      ))}
    </div>
  );
}

function RunRow({
  run,
  onOpenRun,
}: {
  run: SessionRun;
  onOpenRun?: (run: SessionRun) => void;
}) {
  // An in-flight run started by library-agent id has no name in its tool
  // input, so the row fetches it rather than showing a placeholder.
  const { data: fetchedName } = useGetV2GetLibraryAgent(
    run.libraryAgentId ?? "",
    {
      query: {
        enabled: !run.name && !!run.libraryAgentId,
        select: (res) => (res.data as LibraryAgent).name,
      },
    },
  );
  const name = run.name ?? fetchedName ?? "Workflow run";
  const meta = run.startedAt ? formatWhen(run.startedAt) : null;
  // The leading icon carries the status on its own — a tick, a cross, or a
  // spinner reads faster than the word did, so the label is gone.
  const status = getRunStatusDisplay(run.status);
  const content = (
    <>
      <Icon
        icon={status.icon}
        size={16}
        aria-label={run.status?.toLowerCase()}
        tone={status.tone}
        spin={status.spin}
        className="shrink-0"
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <OverflowText
          value={name}
          variant="body"
          leading="5"
          tone="emphasis"
          overflow="fade"
        />
        {meta && (
          <OverflowText
            value={meta}
            variant="body"
            leading="5"
            tone="subtle"
            overflow="fade"
          />
        )}
      </div>
    </>
  );
  // Same bleed as WorkspaceFileCard: the negative margin cancels the list's
  // padding so row content lands on the card's content edge, with the hover
  // background spilling into the gutter.
  const rowClass =
    "flex min-w-0 items-center gap-3 rounded-lg px-2.5 py-1.5 transition-colors hover:bg-surface-muted";

  if (onOpenRun && canOpenSessionRun(run)) {
    return (
      <button
        type="button"
        onClick={() => onOpenRun(run)}
        className={cn(rowClass, "w-full text-left")}
      >
        {content}
      </button>
    );
  }
  if (run.href) {
    return (
      <Link href={run.href} className={rowClass}>
        {content}
      </Link>
    );
  }
  return <div className={rowClass}>{content}</div>;
}

function ScheduleRow({ schedule }: { schedule: SessionSchedule }) {
  const when = schedule.nextRunTime
    ? `Next ${formatWhen(schedule.nextRunTime)}`
    : null;
  const repeats = schedule.cron
    ? safeHumanizeCronExpression(schedule.cron)
    : null;
  const detail = getScheduleDetail(schedule);
  return (
    <div className="flex min-w-0 items-start gap-3 rounded-lg px-2.5 py-1.5 transition-colors hover:bg-surface-muted">
      <Icon
        icon={schedule.isRecurring ? RepeatIcon : ClockIcon}
        size={16}
        tone="body"
        className="mt-0.5 shrink-0"
      />
      <div className="min-w-0 flex-1">
        <Text variant="body" leading="5" tone="emphasis" className="truncate">
          {schedule.name}
        </Text>
        {detail && (
          <Text
            variant="small"
            leading="4"
            tone="muted"
            className="line-clamp-2"
          >
            {detail}
          </Text>
        )}
        {(when || repeats) && (
          // The next run is what the row is for, so it keeps its room and
          // how often it repeats gives way.
          <span className="flex min-w-0 items-center gap-1.5">
            {when && (
              <Text
                as="span"
                variant="small"
                tone="subtle"
                className="shrink-0"
              >
                {when}
              </Text>
            )}
            {when && repeats && (
              <Text as="span" variant="small" tone="subtle" aria-hidden>
                ·
              </Text>
            )}
            {repeats && (
              <Text
                as="span"
                variant="small"
                tone="subtle"
                className="min-w-0 truncate"
                title={[schedule.cron, schedule.timezone]
                  .filter(Boolean)
                  .join(" ")}
              >
                {repeats}
              </Text>
            )}
          </span>
        )}
      </div>
    </div>
  );
}
