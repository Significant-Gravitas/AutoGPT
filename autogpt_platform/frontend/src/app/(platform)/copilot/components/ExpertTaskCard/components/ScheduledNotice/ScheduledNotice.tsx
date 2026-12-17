import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { RepeatIcon } from "@hugeicons/core-free-icons";

interface Props {
  /** When it runs next, e.g. "Fri, Dec 18, 8:00 AM"; unknown leaves it
   *  out. */
  nextRun?: string | null;
}

/** A task set to run again later: nothing to do until then. A plain line;
 *  the header's mark says Scheduled. */
export function ScheduledNotice({ nextRun }: Props) {
  return (
    <div data-testid="expert-task-scheduled" className="flex items-start gap-2">
      <Icon
        icon={RepeatIcon}
        size={14}
        tone="muted"
        aria-hidden="true"
        className="mt-1 shrink-0"
      />
      <Text variant="body" tone="secondary">
        {nextRun
          ? `Next run ${nextRun}. Nothing to do until then.`
          : "It runs again on its schedule. Nothing to do until then."}
      </Text>
    </div>
  );
}
