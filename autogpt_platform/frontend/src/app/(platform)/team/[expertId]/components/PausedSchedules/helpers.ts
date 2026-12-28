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
  const installations = new Map<string, Expert["workflows"]>();
  for (const workflow of expert.workflows) {
    if (!workflow.graph_id) continue;
    const graph = installations.get(workflow.graph_id) ?? [];
    graph.push(workflow);
    installations.set(workflow.graph_id, graph);
  }
  const paused = schedules.flatMap((schedule) => {
    const graph = installations.get(schedule.graph_id) ?? [];
    // The installation recording this job as its install-time schedule is
    // the one to resume it through. A job a removal stopped resumes only
    // through it, and has none once that removal has committed.
    const owner = graph.find(
      (workflow) => workflow.schedule_id === schedule.id,
    );
    const workflowID = schedule.removal_pending
      ? owner?.id
      : (owner ?? graph[0])?.id;
    if (
      !workflowID ||
      !schedule.cron ||
      !schedule.fingerprint ||
      schedule.next_run_time ||
      schedule.expert_id !== expert.id
    )
      return [];
    return [{ schedule, workflowID }];
  });
  const names = new Set<string>();
  const duplicates = new Set<string>();
  for (const { schedule } of paused) {
    const name = scheduleName(schedule);
    if (names.has(name)) duplicates.add(name);
    names.add(name);
  }
  const labels = paused.map(({ schedule }) => {
    const name = scheduleName(schedule);
    return duplicates.has(name)
      ? `${name} (${scheduleDetails(schedule)})`
      : name;
  });
  const counts = new Map<string, number>();
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  // Schedules alike in name, cadence and timezone are numbered in list order.
  const ordinals = new Map<string, number>();
  // An owner can also type the entire generated label as a name.
  const used = new Set<string>();
  return paused.map(({ schedule, workflowID }, index) => {
    const label = labels[index];
    let base = label;
    if (counts.get(label) !== 1) {
      const ordinal = (ordinals.get(label) ?? 0) + 1;
      ordinals.set(label, ordinal);
      base = `${label} #${ordinal}`;
    }
    let unique = base;
    for (let n = 2; used.has(unique); n++) unique = `${base} (${n})`;
    used.add(unique);
    return { schedule, workflowID, label: unique };
  });
}
