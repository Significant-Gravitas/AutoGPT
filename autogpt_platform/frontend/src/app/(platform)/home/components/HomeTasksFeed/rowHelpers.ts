import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { closeSentence } from "@/app/(platform)/copilot/components/ChatTasks/helpers";
import { bareTitle } from "@/app/(platform)/copilot/components/ChatTasks/components/TaskAskPointer/helpers";
import { firstName } from "../HomeTasks/helpers";
import type {
  HomeFinishedTaskView,
  HomeMotionTaskView,
  HomeScheduledTaskView,
  HomeTaskIdeaView,
  HomeTaskStarterView,
} from "../HomeTasks/types";
import { resultLine } from "./cardHelpers";
import { toExpertView } from "./expertHelpers";
import { finishedWhen, nextRunText, weekdayTimeText } from "./timeHelpers";

// One task, or one idea, as a row in a list: the feed's sheets and the
// trial receipt map them the same way.

export function toIdeaView(idea: HomeIdea): HomeTaskIdeaView & {
  title: string;
} {
  return {
    id: idea.suggested_task_id,
    expert: toExpertView(idea.expert),
    title: idea.title,
    ask: idea.ask,
    why: idea.why ?? "",
    gets: (idea.gets ?? []).map(({ label, detail }) => ({ label, detail })),
  };
}

/** An idea as a task to start now, as the first visit lists them. */
export function toStarterView(idea: HomeIdea): HomeTaskStarterView {
  return { ...toIdeaView(idea), steps: [] };
}

export function toFinishedView(
  task: TaskView,
  now: Date,
): HomeFinishedTaskView {
  return {
    id: task.id,
    expert: toExpertView(task.expert),
    title: task.title,
    line: task.result?.summary || resultLine(task.result) || "Finished",
    when: finishedWhen(task.finished_at ?? task.updated_at, now),
  };
}

export function toScheduledView(
  task: TaskView & { weeks_in_a_row?: number },
  now: Date,
): HomeScheduledTaskView {
  const when = nextRunText(task.next_run_at, now);
  return {
    id: task.id,
    expert: toExpertView(task.expert),
    title: task.title,
    line: task.standing || "Runs on its own",
    when: when ? `${when.charAt(0).toUpperCase()}${when.slice(1)}` : undefined,
    nextRun: weekdayTimeText(task.next_run_at, now),
    weeksInARow: task.weeks_in_a_row ?? 0,
  };
}

/** A task being worked on now, as In motion lists it: what its Expert is
 *  doing and how far its steps have got. */
export function toMotionView(task: TaskView): HomeMotionTaskView {
  const expert = toExpertView(task.expert);
  const total = task.steps_total ?? 0;
  return {
    id: task.id,
    expert,
    title: task.title,
    line: motionLine(task, firstName(expert.name)),
    progress:
      total > 0 ? { done: Math.min(task.steps_done ?? 0, total), total } : null,
    sessionId: task.session_id,
  };
}

/** The answer it carries ("3 approved. Max is on it."); else the step it is
 *  on, quoted ("Max is on “Read the signups”."); else that it is at work. */
function motionLine(task: TaskView, name: string) {
  if (task.answered?.line) return task.answered.line;
  const step = task.standing ? bareTitle(task.standing) : "";
  if (step) return `${name} is on “${step}”${closeSentence(step)}`;
  return `${name} is working on it.`;
}
