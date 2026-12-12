import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import {
  TaskStatusDot,
  type TaskStatusTone,
} from "../../../ChatTasks/components/TaskStatusDot/TaskStatusDot";
import { statusWord, type ExpertTaskStatus } from "../../helpers";

interface Props {
  status: ExpertTaskStatus;
  /** A turn works on it now: a working dot pulses. */
  live?: boolean;
}

// Done is the success tick; every other status is a dot. Only work going on
// and a call for the person take a hue.
const DOT_TONES: Record<Exclude<ExpertTaskStatus, "done">, TaskStatusTone> = {
  working: "working",
  needs_you: "needs_you",
  scheduled: "quiet",
  stuck: "quiet",
  cancelled: "quiet",
};

/** A task's status as a dot and a grey word, the StatusBadge pattern. The
 *  card's live line says the same aloud, so this is for the eye. */
export function StatusMark({ status, live = false }: Props) {
  return (
    <span
      aria-hidden="true"
      data-testid="expert-task-status"
      className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap"
    >
      {status === "done" ? (
        <Icon icon={Tick02Icon} size={12} tone="success" />
      ) : (
        <TaskStatusDot tone={DOT_TONES[status]} place="line" live={live} />
      )}
      <Text as="span" variant="small" weight="medium" tone="secondary">
        {statusWord(status)}
      </Text>
    </span>
  );
}
