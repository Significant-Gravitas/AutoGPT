import { Text } from "@/components/atoms/Text/Text";
import { TaskStatusDot } from "../../../ChatTasks/components/TaskStatusDot/TaskStatusDot";

interface Props {
  text: string;
  tone: "working" | "waiting";
  /** No turn runs, so the dot does not pulse. */
  still?: boolean;
}

/** Where things stand right now, e.g. "Reading the 8 requests". The dot
 *  pulses only while a turn runs and motion is welcome. */
export function LiveLine({ text, tone, still = false }: Props) {
  return (
    <div className="flex items-start gap-2" data-testid="expert-task-line">
      <span className="flex h-6 shrink-0 items-center">
        <TaskStatusDot
          tone={tone === "working" ? "working" : "needs_you"}
          place="line"
          live={!still}
        />
      </span>
      <Text
        variant="body-md"
        weight="medium"
        tone="primary"
        className="min-w-0 flex-1 break-words"
      >
        {text}
      </Text>
    </div>
  );
}
