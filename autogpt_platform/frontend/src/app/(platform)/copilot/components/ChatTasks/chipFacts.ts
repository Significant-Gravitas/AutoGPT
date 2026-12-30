import type { TaskView } from "@/app/api/__generated__/models/taskView";
import {
  stepsDone,
  type ExpertTaskStatus,
  type ExpertTaskStep,
} from "../ExpertTaskCard/helpers";
import type { TodoItem } from "../TaskProgressBar/helpers";
import type { TaskStatusTone } from "./components/TaskStatusDot/TaskStatusDot";
import { bareTitle } from "./components/TaskAskPointer/helpers";
import {
  cardStatus,
  isClosedTask,
  overlayLiveSteps,
  recordSteps,
} from "./helpers";
import type { TaskChipFacts } from "./taskChipStore";

const CHIP_TONES: Record<ExpertTaskStatus, TaskStatusTone> = {
  working: "working",
  needs_you: "needs_you",
  scheduled: "quiet",
  stuck: "quiet",
  done: "quiet",
  cancelled: "quiet",
};

interface Args {
  tasks: TaskView[];
  live: { taskId: string; todos: TodoItem[] } | null;
  chatRunning: boolean;
  /** A reply runs now: the dot moves only while it does, as the card's. */
  replyRunning: boolean;
}

/** The chip for the chat's newest open task, with the same steps and count
 *  its card shows; none when no task is open. A task that needs the person
 *  says so in words beside its dot, which says nothing aloud. */
export function chipFacts({
  tasks,
  live,
  chatRunning,
  replyRunning,
}: Args): TaskChipFacts | null {
  const view = tasks.filter((task) => !isClosedTask(task)).at(-1);
  if (!view) return null;
  const todos = live?.taskId === view.id ? live.todos : null;
  const steps = overlayLiveSteps(recordSteps(view.steps), todos);
  const status = cardStatus(view, chatRunning, steps);
  const title = bareTitle(view.title);
  const lead = chipLead(status, steps);
  return {
    taskId: view.id,
    lead,
    title,
    label: lead ? `${lead}: ${title}` : title,
    tone: CHIP_TONES[status],
    live: status === "working" && replyRunning,
  };
}

/** What comes first on the chip: a narrow screen cuts the line from its
 *  end, so what the task needs, or how far it got, is never what goes. */
function chipLead(status: ExpertTaskStatus, steps: ExpertTaskStep[]) {
  if (status === "needs_you") return "Needs you";
  return steps.length > 0 ? stepsDone(steps) : null;
}
