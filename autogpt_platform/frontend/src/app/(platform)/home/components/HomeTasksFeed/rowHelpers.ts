import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTaskIdeaView,
  HomeTaskStarterView,
} from "../HomeTasks/types";
import { resultLine } from "./cardHelpers";
import { toExpertView } from "./expertHelpers";
import { finishedWhen, nextRunText } from "./timeHelpers";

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
  task: TaskView,
  now: Date,
): HomeScheduledTaskView {
  const when = nextRunText(task.next_run_at, now);
  return {
    id: task.id,
    expert: toExpertView(task.expert),
    title: task.title,
    line: task.standing || "Runs on its own",
    when: when ? `${when.charAt(0).toUpperCase()}${when.slice(1)}` : undefined,
  };
}
