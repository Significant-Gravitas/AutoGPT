import type { Expert } from "@/app/api/__generated__/models/expert";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";

export function scheduleName(schedule: GraphExecutionJobInfo) {
  return schedule.name || schedule.agent_name || "Untitled schedule";
}

// Tells apart paused schedules that share a name.
export function scheduleDetails(schedule: GraphExecutionJobInfo) {
  return `${safeHumanizeCronExpression(schedule.cron)}, ${schedule.timezone || "UTC"}`;
}

export function resumeErrorMessage(error: unknown) {
  const status = error instanceof ApiError ? error.status : undefined;
  switch (status) {
    case 402:
      return "The plan this expert is on does not cover running it.";
    case 404:
      return "This schedule was changed or removed. The list now shows its current state.";
    case 409:
      return "This expert's schedules are paused or being changed. Try again in a moment.";
    default:
      return "Please try again.";
  }
}

export function pausedSchedules(
  expert: Expert,
  schedules: GraphExecutionJobInfo[],
) {
  const workflows = new Map<string, string>();
  for (const workflow of expert.workflows) {
    if (workflow.graph_id && !workflows.has(workflow.graph_id))
      workflows.set(workflow.graph_id, workflow.id);
  }
  const paused = schedules.filter(
    (job) =>
      job.cron &&
      job.fingerprint &&
      !job.next_run_time &&
      job.expert_id === expert.id &&
      workflows.has(job.graph_id),
  );
  const names = new Set<string>();
  const duplicates = new Set<string>();
  for (const schedule of paused) {
    const name = scheduleName(schedule);
    if (names.has(name)) duplicates.add(name);
    names.add(name);
  }
  return paused.map((schedule) => ({
    schedule,
    workflowID: workflows.get(schedule.graph_id),
    showDetails: duplicates.has(scheduleName(schedule)),
  }));
}
