import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { scheduleName } from "./helpers";
import { useResumeSchedule } from "./useResumeSchedule";

interface Props {
  expertID: string;
  workflowID: string | undefined;
  schedule: GraphExecutionJobInfo;
  showDetails: boolean;
}

export function PausedSchedule({
  expertID,
  workflowID,
  schedule,
  showDetails,
}: Props) {
  const name = scheduleName(schedule);
  const label = showDetails
    ? `${name} (${schedule.cron} ${schedule.timezone || "UTC"}, ${schedule.id})`
    : name;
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
