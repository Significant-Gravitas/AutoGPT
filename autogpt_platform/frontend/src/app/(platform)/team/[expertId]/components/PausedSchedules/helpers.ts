import type { Expert } from "@/app/api/__generated__/models/expert";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";

export function scheduleName(schedule: GraphExecutionJobInfo) {
  return schedule.name || schedule.agent_name || "Untitled schedule";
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
