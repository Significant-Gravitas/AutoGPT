import { Text } from "@/components/atoms/Text/Text";
import { TaskStatusDot } from "../../../ChatTasks/components/TaskStatusDot/TaskStatusDot";
import { decisionLines, type ExpertTaskDecision } from "../../helpers";

interface Props {
  decision: ExpertTaskDecision;
}

/** What came of the customer's answer, once they answered. */
export function DecidedSummary({ decision }: Props) {
  const lines = decisionLines(decision);
  if (!lines.main && !lines.check) return null;
  return (
    <section
      aria-label="Decided"
      data-testid="expert-task-decided"
      className="flex flex-col gap-1"
    >
      <Text variant="body-sm" weight="medium" tone="secondary">
        Decided
      </Text>
      {lines.main ? (
        <Text variant="body-md" tone="primary" className="break-words">
          {lines.main}
        </Text>
      ) : null}
      {lines.check ? (
        <div className="flex items-start gap-2">
          <span className="flex h-6 shrink-0 items-center">
            <TaskStatusDot tone="needs_you" place="line" />
          </span>
          <Text variant="body-md" tone="secondary">
            {lines.check}
          </Text>
        </div>
      ) : null}
    </section>
  );
}
