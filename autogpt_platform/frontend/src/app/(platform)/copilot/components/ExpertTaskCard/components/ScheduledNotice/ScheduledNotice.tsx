import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { RepeatIcon } from "@hugeicons/core-free-icons";

interface Props {
  /** When it runs next, e.g. "Dec 8, 9:00 AM"; unknown leaves it out. */
  nextRun?: string | null;
}

/** A task set to run again later: nothing to do until then. */
export function ScheduledNotice({ nextRun }: Props) {
  return (
    <div
      data-testid="expert-task-scheduled"
      className="flex flex-col gap-1 rounded-xl bg-info-surface px-3.5 py-3"
    >
      <div className="flex items-center gap-2" aria-hidden="true">
        <Icon icon={RepeatIcon} size={16} tone="info" />
        <Text as="span" variant="body" weight="medium" tone="info-strong">
          Scheduled
        </Text>
      </div>
      <Text variant="body" tone="body">
        {nextRun
          ? `Next run ${nextRun}. Nothing to do until then.`
          : "It runs again on its schedule. Nothing to do until then."}
      </Text>
    </div>
  );
}
