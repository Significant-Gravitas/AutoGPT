import { Calendar03Icon } from "@hugeicons/core-free-icons";
import { useNextRun } from "@/app/(platform)/components/PlanLine/useNextRun";
import type { HomeUpcomingTask } from "@/app/api/__generated__/models/homeUpcomingTask";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { WorkflowAvatar } from "@/components/molecules/WorkflowAvatar/WorkflowAvatar";
import { formatUntil } from "../helpers";

interface Props {
  item: HomeUpcomingTask;
}

export function UpcomingRow({ item }: Props) {
  const isChat = item.kind === "followup";
  const { paused, onlyIf } = useNextRun(undefined, {
    isChat,
    canBeOnce: isChat,
  });
  return (
    <div
      // oxlint-disable-next-line design-system/no-arbitrary-values -- the 60px indent lines the row up with the timeline column; the spacing scale has 14 (56px) and 16 (64px)
      className="relative flex items-center gap-3 py-2 pr-4 pl-[3.75rem]"
    >
      <span className="absolute top-1/2 left-4 z-raised flex size-9 -translate-y-1/2 items-center justify-center rounded-full bg-surface">
        <TaskMarker item={item} />
      </span>
      <div className="min-w-0 flex-1">
        <Text
          variant="body"
          weight="medium"
          leading="5"
          tone="primary"
          className="truncate"
        >
          <span>{item.title}</span>
          {item.kind === "agent" ? (
            <span className="font-normal text-foreground-tertiary">
              {" "}
              workflow
            </span>
          ) : null}
        </Text>
        <Text
          variant="body"
          tone="muted"
          // What the run hangs on stays in sight.
          className={onlyIf ? "break-words" : "truncate"}
        >
          {item.expert?.name ??
            (item.kind === "followup" ? "Follow-up" : "Scheduled task")}
          <span aria-hidden="true"> · </span>
          <span className="tabular-nums">
            {paused ?? `${formatUntil(item.next_run_time)}${onlyIf}`}
          </span>
        </Text>
      </div>
    </div>
  );
}

/** The expert who will do the work is the marker; a workflow shows its own
 *  picture, and the glyph only stands in for a follow-up. */
function TaskMarker({ item }: Props) {
  if (item.expert) {
    return (
      <ExpertAvatar
        name={item.expert.name}
        avatarUrl={item.expert.avatar_url}
        size={36}
      />
    );
  }
  if (item.kind === "agent") {
    return (
      <WorkflowAvatar name={item.title} imageUrl={item.image_url} size={36} />
    );
  }
  return (
    <span className="flex size-9 items-center justify-center rounded-full bg-surface-hover text-foreground-tertiary ring-2 ring-surface">
      <Icon icon={Calendar03Icon} size={15} aria-hidden="true" />
    </span>
  );
}
