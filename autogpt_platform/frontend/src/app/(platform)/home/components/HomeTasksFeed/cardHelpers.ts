import type { ExpertTaskResult } from "@/app/api/__generated__/models/expertTaskResult";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type {
  HomeTaskAction,
  HomeTaskCardView,
  HomeTaskChoice,
  HomeTaskExpertView,
  HomeTaskFact,
  HomeTaskPreviewSection,
  HomeTaskResult,
  HomeTaskWork,
} from "../HomeTasks/types";
import { firstName } from "../HomeTasks/helpers";
import { toApprovalsView } from "./approvalCard";
import { toExpertView } from "./expertHelpers";
import { waitingSince } from "./timeHelpers";

export const RETRY_ACTION = "retry";

/** One feed card in the view model Home's cards draw. */
export function toCardView(card: HomeTaskCard, now: Date): HomeTaskCardView {
  const expert = toExpertView(card.expert);
  const task = card.task;
  const base: HomeTaskCardView = {
    id: card.id,
    kind: card.kind,
    label: shortLabel(card.kind, expert.name),
    title: task.title,
    expert,
    ask: card.ask,
    whyNow: card.kind === "result" ? null : whyNow(card, now),
    holds: card.holds ?? 0,
    skipped: Boolean(card.skipped),
    facts: progressFacts(task.result),
  };
  switch (card.kind) {
    case "approvals": {
      const view = toApprovalsView(card.approvals ?? [], expert.name);
      const parts = view.group.parts.length;
      return {
        ...base,
        // A short step label, as the prototype's "10 emails".
        label:
          parts > 1
            ? `${parts} ${view.group.noun.many}`
            : `${ownerOf(expert.name)} ${view.group.noun.one}`,
        approvals: view.group,
        facts: [...view.facts, ...(base.facts ?? [])],
        note: view.note,
        work: view.work ?? stepsWork(task, `Where ${expert.name} is`, card.ask),
      };
    }
    case "result":
      return {
        ...base,
        facts: undefined,
        result: toResult(card, task),
        work: stepsWork(task, `What ${expert.name} did`, card.ask),
      };
    default: {
      const choices = choicesOf(card);
      const context = (choices && card.context) || null;
      return {
        ...base,
        // A pick answers it here; the chat stays one quiet link away.
        actions: choices ? [] : askActions(card),
        choices,
        // A generic ask ("Can you connect the account I need?") says which
        // task it is for; a pick shows what it decides on instead.
        facts: choices ? base.facts : [forFact(task), ...(base.facts ?? [])],
        work: context
          ? contextWork(context, expert)
          : stepsWork(task, stepsTitle(card, expert), card.ask),
      };
    }
  }
}

/** A question one pick answers offers its choices; one with several picks
 *  or none is answered in the chat. */
function choicesOf(card: HomeTaskCard): HomeTaskChoice[] | undefined {
  const options = card.options ?? [];
  if (card.kind !== "question" || !options.length || card.allow_multiple) {
    return undefined;
  }
  return options.map((label, index) => ({ id: String(index), label }));
}

function askActions(card: HomeTaskCard): HomeTaskAction[] {
  if (card.kind === "stuck") {
    const stopped = card.task.steps?.some(
      (step) => step.state === "failed" || step.state === "doing",
    );
    return [
      {
        kind: "custom",
        id: RETRY_ACTION,
        label: stopped ? "Try that step again" : "Try again",
        confirmation: `${toExpertView(card.expert).name} is trying again.`,
      },
    ];
  }
  if (card.kind === "setup") {
    return [{ kind: "open_chat", label: "Connect it in the chat" }];
  }
  return [{ kind: "open_chat", label: "Answer in the chat" }];
}

/** What a pick decides on, as the Expert wrote it: the prototype's draft
 *  pane beside the choices. */
export function contextWork(
  context: string,
  expert: HomeTaskExpertView,
): HomeTaskWork {
  return {
    kind: "preview",
    sections: [contextSection(context, expert)],
  };
}

export function contextSection(
  context: string,
  expert: HomeTaskExpertView,
): HomeTaskPreviewSection {
  return {
    title: `What ${expert.name} wrote`,
    paragraphs: [],
    markdown: context,
  };
}

function stepsTitle(card: HomeTaskCard, expert: HomeTaskExpertView) {
  return card.kind === "stuck"
    ? `Where ${expert.name} stopped`
    : `Where ${expert.name} is`;
}

/** Why the card is here now. What it holds up comes first; an ask from an
 *  earlier day says how long it has waited; else the feed's own reason. */
function whyNow(card: HomeTaskCard, now: Date) {
  if ((card.holds ?? 0) > 0 && card.why_now) return card.why_now;
  return waitingSince(card.created_at, now) ?? (card.why_now || null);
}

function toResult(card: HomeTaskCard, task: TaskView): HomeTaskResult {
  const step = task.next_step;
  const offered = step && (step.state ?? "offered") === "offered";
  const summary = card.why_now && card.why_now !== card.ask ? card.why_now : "";
  return {
    summary,
    files: (task.result?.files ?? []).map((file) => ({
      id: file.id,
      name: file.name,
    })),
    nextStep: offered ? { ask: step.ask, button: step.button } : null,
  };
}

function stepsWork(
  task: TaskView,
  title: string,
  ask: string,
): HomeTaskWork | null {
  if (!task.steps?.length) return null;
  return {
    kind: "steps",
    title,
    steps: task.steps.map((step) => ({
      name: step.name,
      state: step.state ?? "todo",
    })),
    note: paneNote(task, ask),
  };
}

/** Where the task stands, unless that only repeats a step or the ask. */
function paneNote(task: TaskView, ask: string) {
  const note = task.standing?.trim();
  if (!note || note === ask) return undefined;
  if (task.steps?.some((step) => step.name.trim() === note)) return undefined;
  return note;
}

/** The fact that names the task a card is for. */
export const FOR_LABEL = "For";

function forFact(task: TaskView): HomeTaskFact {
  return { label: FOR_LABEL, value: task.title, names: true };
}

const KIND_WORDS: Record<HomeTaskCardView["kind"], string> = {
  approvals: "OK",
  question: "question",
  setup: "sign-in",
  stuck: "stuck task",
  result: "result",
};

/** The stepper's short tag: whose card and what kind ("Frankie's sign-in"),
 *  as the prototype's "Refund"; the task's title stays in its name. */
function shortLabel(kind: HomeTaskCardView["kind"], name: string) {
  return `${ownerOf(name)} ${KIND_WORDS[kind]}`;
}

/** Whose a tag is, by first name, so a long name leaves room for the kind. */
export function ownerOf(name: string) {
  return `${firstName(name)}'s`;
}

/** What the answers so far came to, as the card says it, in the past form
 *  of what they did: "9 sent, 1 failed", "8 created, 2 not created". */
export function resultLine(result: ExpertTaskResult | null | undefined) {
  if (!result) return "";
  const verb = result.verb || "sent";
  const parts = [
    [result.sent, `${result.sent} ${verb}`],
    [result.not_sent, `${result.not_sent} not ${verb}`],
    [result.failed, `${result.failed} failed`],
    [result.unconfirmed, `can't confirm ${result.unconfirmed}`],
  ]
    .filter(([count]) => Boolean(count))
    .map(([, text]) => String(text));
  const line = parts.join(", ");
  return line.charAt(0).toUpperCase() + line.slice(1);
}

function progressFacts(
  result: ExpertTaskResult | null | undefined,
): HomeTaskFact[] | undefined {
  const line = resultLine(result);
  return line ? [{ label: "So far", value: line }] : undefined;
}
