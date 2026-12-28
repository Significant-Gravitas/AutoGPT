import type { Expert } from "@/app/api/__generated__/models/expert";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Text } from "@/components/atoms/Text/Text";
import { Alert } from "@/components/molecules/Alert/Alert";
import { PausedSchedule } from "./PausedSchedule";
import { pausedSchedules } from "./helpers";

interface Props {
  expert: Expert;
  schedules: GraphExecutionJobInfo[];
}

export function PausedSchedules({ expert, schedules }: Props) {
  const paused = pausedSchedules(expert, schedules);
  if (!paused.length) return null;
  return (
    <Alert variant="warning">
      <div className="flex flex-col gap-2">
        <Text as="h2" variant="body-md" weight="medium" tone="warning">
          Paused schedules
        </Text>
        <Text variant="small">
          Otto won&apos;t run these workflows until you resume them, since they
          were paused by you or stopped when this expert was fired or a workflow
          changed; each run of a resumed schedule spends credits.
        </Text>
        <ul aria-label="Paused schedules" className="space-y-2">
          {paused.map(({ schedule, workflowID, label }) => (
            <PausedSchedule
              key={schedule.id}
              expertID={expert.id}
              workflowID={workflowID}
              schedule={schedule}
              label={label}
            />
          ))}
        </ul>
      </div>
    </Alert>
  );
}
