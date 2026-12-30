import { Text } from "@/components/atoms/Text/Text";
import { TaskStatusDot } from "@/app/(platform)/copilot/components/ChatTasks/components/TaskStatusDot/TaskStatusDot";

/** "New" at the end of a result's byline: the info dot and a grey word,
 *  never a filled pill. */
export function NewMark() {
  return (
    <span className="flex shrink-0 items-center gap-1.5">
      <TaskStatusDot tone="new" place="line" />
      <Text as="span" variant="small" weight="medium" tone="secondary">
        New
      </Text>
    </span>
  );
}
