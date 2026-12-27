import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { scheduleName } from "./helpers";
import { useResumeSchedule } from "./useResumeSchedule";

interface Props {
  expertID: string;
  workflowID: string;
  schedule: GraphExecutionJobInfo;
  label: string;
}

export function PausedSchedule({
  expertID,
  workflowID,
  schedule,
  label,
}: Props) {
  const name = scheduleName(schedule);
  const { resume, isPending } = useResumeSchedule(
    expertID,
    workflowID,
    schedule,
    name,
  );
  return (
    <li className="flex items-center justify-between gap-3">
      <Text variant="small" className="min-w-0 break-words">
        {label}
      </Text>
      <Button
        variant="secondary"
        size="small"
        className="shrink-0"
        aria-label={`Resume ${label}`}
        loading={isPending}
        onClick={resume}
      >
        Resume
      </Button>
    </li>
  );
}
