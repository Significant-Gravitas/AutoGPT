import type { Expert } from "@/app/api/__generated__/models/expert";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Text } from "@/components/atoms/Text/Text";
import { PausedSchedule } from "./PausedSchedule";
import { resumableSchedules, uniqueScheduleLabels } from "./helpers";

interface Props {
  expert: Expert;
  schedules: GraphExecutionJobInfo[];
}

export function PausedSchedules({ expert, schedules }: Props) {
  const paused = resumableSchedules(expert, schedules);
  if (!paused.length) return null;
  const labels = uniqueScheduleLabels(paused.map(({ schedule }) => schedule));
  const expertName = expert.name.trim() || "this expert";
  return (
    <section className="flex flex-col gap-2 rounded-lg border border-border-base px-4 py-3">
      <Text as="h2" variant="body-md" weight="medium">
        Paused schedules
      </Text>
      <Text variant="small" tone="secondary">
        These workflows won&apos;t run until you resume them. You paused them,
        or they stopped when {expertName} was fired or a workflow changed. Each
        run of a resumed schedule spends credits.
      </Text>
      <ul aria-label="Paused schedules" className="space-y-2">
        {paused.map(({ schedule, workflowID }, index) => (
          <PausedSchedule
            key={schedule.id}
            expertID={expert.id}
            workflowID={workflowID}
            schedule={schedule}
            label={labels[index]}
          />
        ))}
      </ul>
    </section>
  );
}
