import type { UIMessage } from "ai";

import {
  toChainRow,
  type ChainRow,
} from "@/app/(platform)/copilot/components/ToolChain/helpers";
import { stripMarkdownForSpeech } from "@/app/(platform)/copilot/voice/stripMarkdownForSpeech";
import type { ExpertsLabels } from "@/services/experts/experts-label";

import { isThisWeek } from "../../dates";
import type { Named } from "../../useReader";
import { MOST_LATEST_RUNS, type Run } from "../../useTeamRuns";

/** A run without a chat has nothing to open: it never got that far, or its chat
 *  was deleted later. Only a reason tells that it didn't run. */
export function didNotRun(run: Run) {
  return (
    run.status === "failed" && run.session_id === null && run.reason !== null
  );
}

/** Under the run's name in the list. */
export function describeRun(run: Run) {
  if (run.status === "running") return "Running now";
  if (run.session_id === null) {
    if (run.status === "succeeded") return "Its record was deleted.";
    return run.reason ? `Didn't run. ${run.reason}` : "No record of this run.";
  }
  if (run.status === "failed") {
    return run.reason ? `Failed. ${run.reason}` : "Failed.";
  }
  return run.result ? toPlainText(run.result) : "";
}

/** On the Overview, where there is no second line. */
export function nameRun(run: Run) {
  if (run.status !== "failed") return run.title;
  if (didNotRun(run)) return `${run.title} · didn't run`;
  return `${run.title} · ${run.session_id ? "failed" : "no record"}`;
}

/** The Overview's figure, counted in the latest runs the server gives. */
export function countThisWeek(runs: Run[], timeZone: string, now?: Date) {
  const week = runs.filter((run) =>
    isThisWeek(new Date(run.started_at), { timeZone, now }),
  );
  const missed = week.filter(didNotRun).length;
  const isMore = week.length === MOST_LATEST_RUNS;
  return {
    value: isMore ? `${week.length}+` : `${week.length}`,
    detail:
      week.length === 0
        ? "None yet"
        : missed === 0
          ? "All ran"
          : `${missed} didn't run`,
  };
}

export const RUN_MARKS = {
  succeeded: { label: "Done", variant: "success" },
  failed: { label: "Failed", variant: "error" },
  running: { label: "Running", variant: "info" },
} as const;

/** "took 3 min", or null while it runs. */
export function sayDuration({ started_at, ended_at }: Run) {
  if (!ended_at) return null;
  const ms = new Date(ended_at).getTime() - new Date(started_at).getTime();
  return `took ${Math.max(1, Math.round(ms / 60_000))} min`;
}

export function sayUsage(who: Named | null) {
  if (!who) return null;
  return who === "you" ? "Ran on your usage." : `Ran on ${who.name}'s usage.`;
}

interface ReadArgs {
  run: Run;
  messages: UIMessage[];
  /** The first messages are loaded too. */
  isFromStart: boolean;
  labels: ExpertsLabels;
}

/** A run's messages as the page shows them: what it was told, what it did one
 *  line each, and what it wrote last. */
export function readRun({ run, messages, isFromStart, labels }: ReadArgs) {
  const told = messages.find(({ role }) => role === "user");
  const parts = messages
    .filter(({ role }) => role === "assistant")
    .flatMap((message) => message.parts);
  const last = parts.findLastIndex(
    (part) => part.type === "text" && part.text.trim() !== "",
  );
  const lastPart = parts[last];
  const isDone = run.status === "succeeded";
  const written = lastPart?.type === "text" ? lastPart.text : null;
  return {
    instructions: isFromStart && told ? textOf(told) : null,
    result: isDone ? (written ?? run.result) : null,
    steps: parts.flatMap((part, index): ChainRow[] => {
      if (isDone && index === last) return [];
      // Thinking isn't something it did.
      if (part.type === "reasoning") return [];
      if (part.type === "text") return sayText(part.text, index);
      const row = toChainRow(part, index, labels);
      return row ? [row] : [];
    }),
  };
}

function toPlainText(markdown: string) {
  return stripMarkdownForSpeech(markdown).replace(/\s+/g, " ").trim();
}

function sayText(text: string, index: number): ChainRow[] {
  const line = toPlainText(text);
  return line
    ? [
        {
          key: `text-${index}`,
          category: "narration",
          text: line,
          state: "done",
        },
      ]
    : [];
}

function textOf(message: UIMessage) {
  return message.parts
    .flatMap((part) => (part.type === "text" ? [part.text] : []))
    .join("\n\n");
}
