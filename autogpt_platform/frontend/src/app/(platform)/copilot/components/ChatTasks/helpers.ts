import type { ExpertTaskResult as ApiResult } from "@/app/api/__generated__/models/expertTaskResult";
import type { ExpertTaskStep as ApiStep } from "@/app/api/__generated__/models/expertTaskStep";
import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { getExpertRoleLabel } from "@/services/experts/expert-role-label";
import { getHomeSessionHref } from "@/services/org-team/builder";
import type { ExpertIdentity, ExpertIdentityMap } from "../../useExpertMap";
import {
  MAX_RESULT_POINTS,
  type ExpertTaskDecision,
  type ExpertTaskNextStep,
  type ExpertTaskPerson,
  type ExpertTaskResult,
  type ExpertTaskStatus,
  type ExpertTaskStep,
  type ExpertTaskStepState,
} from "../ExpertTaskCard/helpers";
import type { TodoItem } from "../TaskProgressBar/helpers";

// Shown for an Expert whose details did not load: never Otto's name.
const UNKNOWN_TEAMMATE = "Your teammate";

const PROGRESS: Record<ExpertTaskStepState, number> = {
  todo: 0,
  doing: 1,
  failed: 1,
  done: 2,
};

const TODO_STATES: Record<TodoItem["status"], ExpertTaskStepState> = {
  pending: "todo",
  in_progress: "doing",
  completed: "done",
};

/** Closed for good: done, or cancelled (an archived chat reads as one). */
export function isClosedTask(view: TaskView) {
  return (
    view.status === "DONE" ||
    view.status === "CANCELLED" ||
    view.live_status === "CANCELLED"
  );
}

export function hasWaitingApproval(view: TaskView) {
  return (view.approvals ?? []).some((approval) => approval.waiting);
}

/** What the card shows. While the chat runs a turn an open task is
 *  Working, as the server says once it reads the chat; one that waits for
 *  the person's OK stays their call, since nothing goes on without it, and
 *  so does a sign-in asked during the reply, which the server reads as
 *  needing them while the record still says Working. Once *steps* (the
 *  record's, with the running turn's ticks over them) are all done, that
 *  sign-in asks nothing: the work went on without it, as the server reads
 *  it once the ticks reach it. */
export function cardStatus(
  view: TaskView,
  chatRunning: boolean,
  steps: ExpertTaskStep[] = recordSteps(view.steps),
): ExpertTaskStatus {
  if (view.status === "CANCELLED" || view.live_status === "CANCELLED")
    return "cancelled";
  if (view.status === "DONE") return "done";
  if (view.status === "NEEDS_YOU" && hasWaitingApproval(view))
    return "needs_you";
  if (
    view.status === "WORKING" &&
    view.live_status === "NEEDS_YOU" &&
    !allDone(steps)
  )
    return "needs_you";
  if (chatRunning || view.live_status === "WORKING") return "working";
  if (view.status === "NEEDS_YOU") return "needs_you";
  if (view.status === "SCHEDULED") return "scheduled";
  if (view.status === "STUCK") return "stuck";
  return "working";
}

function allDone(steps: ExpertTaskStep[]) {
  return steps.length > 0 && steps.every((step) => step.state === "done");
}

/** Who has the task, with the roster's name, face and title when it has
 *  them; null is Otto. */
export function personOf(
  expert: TaskExpert | null | undefined,
  roster: ExpertIdentityMap,
): ExpertTaskPerson | null {
  if (!expert) return null;
  const known = roster.get(expert.id);
  const role = known
    ? known.jobTitle || getExpertRoleLabel(known.role ?? "")
    : getExpertRoleLabel(expert.role);
  return {
    id: expert.id,
    name: known?.name || expert.name || UNKNOWN_TEAMMATE,
    role,
    avatarUrl: known?.avatarUrl ?? expert.avatar_url ?? null,
    color: known?.color ?? null,
  };
}

export function recordSteps(steps: ApiStep[] | undefined): ExpertTaskStep[] {
  return (steps ?? []).map((step) => ({
    name: step.name,
    state: step.state ?? "todo",
  }));
}

function ahead(
  before: ExpertTaskStep | undefined,
  latest: ExpertTaskStepState,
): ExpertTaskStepState {
  if (!before) return latest;
  if (PROGRESS[latest] > PROGRESS[before.state]) return latest;
  if (PROGRESS[latest] === PROGRESS[before.state] && latest !== "todo")
    return latest;
  return before.state;
}

/** The running turn's to-do ticks over the saved steps, forward only: the
 *  newest list's names in its order, each keeping the saved tick when that
 *  one is further along. The keeper applies the same rule after the turn,
 *  so the card does not jump when the record catches up. */
export function overlayLiveSteps(
  saved: ExpertTaskStep[],
  live: TodoItem[] | null,
): ExpertTaskStep[] {
  if (!live || live.length === 0) return saved;
  const unmatched = [...saved];
  return live
    .filter((item) => item.content.trim())
    .map((item) => {
      const name = item.content.trim();
      const index = unmatched.findIndex((step) => step.name === name);
      const before = index >= 0 ? unmatched.splice(index, 1)[0] : undefined;
      return { name, state: ahead(before, TODO_STATES[item.status]) };
    });
}

/** Where things stand: the step being worked on while the chat runs, what
 *  it waits on while it needs the customer, else the keeper's line. A card
 *  that reads Working only because the chat runs a reply never shows the
 *  record's waiting line, as the server's own live line does not. */
export function currentLine(
  view: TaskView,
  status: ExpertTaskStatus,
  live: TodoItem[] | null,
  voice: "expert" | "fact" = "expert",
) {
  if (status === "working" && live) {
    const active = live.find((item) => item.status === "in_progress");
    if (active) return active.activeForm || active.content;
  }
  if (status === "working" && view.live_status !== "WORKING") {
    const steps = view.steps ?? [];
    const step =
      steps.find((item) => item.state === "doing") ??
      steps.find((item) => item.state !== "done");
    return step?.name ?? null;
  }
  if (status === "needs_you" && view.waiting_on) {
    return voice === "expert"
      ? needLine(view.waiting_on)
      : waitingLine(view.waiting_on);
  }
  return view.standing || null;
}

/** What the task waits on, as a fact, for a card the Expert does not speak
 *  on (the pointer in the chat that handed the task over): "Your answer" is
 *  "Waiting on your answer", as the server's own standing line says it. */
export function waitingLine(words: string) {
  const first = words.split(" ", 1)[0];
  if (first !== "You" && first !== "Your") return `Waiting on you: ${words}`;
  return `Waiting on ${words.charAt(0).toLowerCase()}${words.slice(1)}`;
}

/** What the task waits on, said by the Expert whose face the card shows:
 *  "Your answer" is "I need your answer.", "You to connect GitHub" is
 *  "I need you to connect GitHub.". Other words stay as they are. */
export function needLine(words: string) {
  const first = words.split(" ", 1)[0];
  if (first !== "You" && first !== "Your") return words;
  const said = `${words.charAt(0).toLowerCase()}${words.slice(1)}`;
  return `I need ${said}${/[.!?]$/.test(said) ? "" : "."}`;
}

/** The full stop after a quoted title or an ask, left out when the words
 *  end a sentence already: a question, an exclamation, a title trimmed with
 *  "…", or an ask's own full stop. A quoted title loses its own full stop
 *  first (`bareTitle`), so this one goes after the quote. */
export function closeSentence(text: string) {
  return /[.?!…]$/.test(text.trimEnd()) ? "" : ".";
}

/** "8 sent, 2 not sent": what came of the customer's answers, if any. */
export function decisionOf(
  result: ApiResult | null | undefined,
): ExpertTaskDecision | null {
  if (!result) return null;
  const counts = {
    sent: result.sent ?? 0,
    notSent: result.not_sent ?? 0,
    failed: result.failed ?? 0,
    unconfirmed: result.unconfirmed ?? 0,
  };
  if (!Object.values(counts).some((count) => count > 0)) return null;
  return { ...counts, verb: result.verb || undefined };
}

/** The result the card shows: the server's lead (`result_lead`, the words
 *  Home's result card leads with), up to three points and the files. A
 *  view without a lead leads with its result line, unless that is the
 *  plain one ("Finished", or "Finished" and the file names), which says
 *  nothing the status mark and the file rows do not. */
export function resultOf(
  view: Pick<TaskView, "result" | "plain_result" | "result_lead">,
): ExpertTaskResult | null {
  const result = view.result;
  const line = view.plain_result ? "" : (result?.summary?.trim() ?? "");
  const lead = view.result_lead?.trim() || line;
  const points = (result?.points ?? [])
    .map((point) => point.trim())
    .filter(Boolean)
    .slice(0, MAX_RESULT_POINTS);
  const files = result?.files ?? [];
  if (!lead && points.length === 0 && files.length === 0) return null;
  return { lead, points, files };
}

export function nextStepOf(view: TaskView): ExpertTaskNextStep | null {
  const step = view.next_step;
  if (!step) return null;
  return { ask: step.ask, button: step.button, state: step.state };
}

/** The Expert's chat, opened at the task's card, in the organization and
 *  team the chat is in (which may not be the ones in view: work handed to
 *  an Expert of another team runs there), so opening it switches to them.
 *  A view whose chat did not load names no place and opens it from here.
 *  Straight to Home, where the chat lives: /copilot sends there with a
 *  redirect that drops the `#task-` mark when the app moves there itself. */
export function taskChatHref(
  task: Pick<TaskView, "id" | "session_id" | "organization_id" | "team_id">,
) {
  const chat = task.organization_id
    ? getHomeSessionHref(
        task.session_id,
        task.organization_id,
        task.team_id ?? null,
      )
    : `/home?sessionId=${encodeURIComponent(task.session_id)}`;
  return `${chat}#${taskCardId(task.id)}`;
}

export function taskCardId(taskId: string) {
  return `task-${taskId}`;
}

export function sameInstant(
  a: Date | string | null | undefined,
  b: Date | string | null | undefined,
) {
  if (!a || !b) return false;
  return new Date(a).getTime() === new Date(b).getTime();
}

/** Hired Experts the task can go to: anyone but who has it. Otto cannot
 *  take a task over, as a task only moves to an Expert's own chat, and a
 *  task that repeats on a schedule stays with its Expert. */
export function teammatesFor(
  team: ExpertIdentity[],
  view: TaskView,
): ExpertTaskPerson[] {
  if (view.status === "SCHEDULED" || view.origin === "SCHEDULE") return [];
  return team
    .filter((member) => member.id !== view.expert?.id)
    .map((member) => ({
      id: member.id,
      name: member.name,
      role: member.jobTitle || getExpertRoleLabel(member.role ?? ""),
      avatarUrl: member.avatarUrl,
      color: member.color ?? null,
    }));
}
