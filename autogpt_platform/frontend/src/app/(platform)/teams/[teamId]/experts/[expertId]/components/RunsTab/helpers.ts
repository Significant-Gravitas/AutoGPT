import type { UIMessage } from "ai";

import {
  toChainRow,
  type ChainRow,
} from "@/app/(platform)/copilot/components/ToolChain/helpers";
import { stripMarkdownForSpeech } from "@/app/(platform)/copilot/voice/stripMarkdownForSpeech";
import type { ExpertsLabels } from "@/services/experts/experts-label";

import type { Named } from "../../useReader";
import type { Run, RunCount } from "../../useTeamRuns";

/** One that never started. No field says so. This relies on how the server logs
 *  it: with a single entry, the end, whose time then stands for the start too
 *  (`runs_from_events` in the backend's `run_log.py`). Any other run ends later
 *  than it starts, also one whose chat was deleted since. */
export function didNotRun({ status, started_at, ended_at }: Run) {
  return (
    status === "failed" &&
    ended_at !== null &&
    new Date(ended_at).getTime() === new Date(started_at).getTime()
  );
}

/** Nothing to open and no reason: it may have run, with its chat deleted since. */
function hasNoRecord(run: Run) {
  return (
    run.status === "failed" &&
    run.session_id === null &&
    !run.reason &&
    !didNotRun(run)
  );
}

/** Under the run's name in the list. */
export function describeRun(run: Run) {
  if (run.status === "running") return "Running now";
  if (run.status === "succeeded" && run.session_id === null) {
    return "Its record was deleted.";
  }
  if (run.status === "succeeded") {
    return run.result ? toPlainText(run.result) : "Done.";
  }
  if (didNotRun(run))
    return ["Didn't run.", run.reason].filter(Boolean).join(" ");
  if (hasNoRecord(run)) return "No record of this run.";
  return ["Failed.", run.reason].filter(Boolean).join(" ");
}

/** On the Overview, where there is no second line. */
export function nameRun(run: Run) {
  if (run.status !== "failed") return run.title;
  if (didNotRun(run)) return `${run.title} · didn't run`;
  return `${run.title} · ${hasNoRecord(run) ? "no record" : "failed"}`;
}

/** Of a routine's latest run, `when` it was: "Last ran today at 9:00 AM". */
export function sayLastRun(run: Run, when: string) {
  if (run.status === "running") return "Running now";
  if (didNotRun(run)) return `Didn't run ${when}`;
  return hasNoRecord(run) ? `No record of its run ${when}` : `Last ran ${when}`;
}

/** Under the Overview's figure. */
export function describeWeek({ runs, did_not_run }: RunCount) {
  if (runs === 0) return "None yet";
  return did_not_run === 0 ? "All ran" : `${did_not_run} didn't run`;
}

export const RUN_MARKS = {
  succeeded: { label: "Done", variant: "success" },
  failed: { label: "Failed", variant: "error" },
  running: { label: "Running", variant: "info" },
} as const;

/** "took 3 min", "took under a minute", or null while it runs. */
export function sayDuration({ started_at, ended_at }: Run) {
  if (!ended_at) return null;
  const ms = new Date(ended_at).getTime() - new Date(started_at).getTime();
  return ms < 60_000
    ? "took under a minute"
    : `took ${Math.round(ms / 60_000)} min`;
}

export function sayUsage(who: Named | null) {
  if (!who) return null;
  return who === "you" ? "Ran on your usage." : `Ran on ${who.name}'s usage.`;
}

// As many characters of a result as its run has in the list.
const RESULT_LENGTH = 2_000;

function isResult(text: string, recorded: string) {
  return [...recorded].length < RESULT_LENGTH
    ? text === recorded
    : text.startsWith(recorded);
}

interface ReadArgs {
  run: Run;
  messages: UIMessage[];
  /** The first messages are loaded too. */
  isFromStart: boolean;
  labels: ExpertsLabels;
}

/** A run's messages as the page shows them: what it was told, what it did one
 *  line each, and its result: the message that the server recorded as such. A
 *  note from a workflow it ran may come after that. */
export function readRun({ run, messages, isFromStart, labels }: ReadArgs) {
  const told = messages.find(({ role }) => role === "user");
  const parts = messages
    .filter(({ role }) => role === "assistant")
    .flatMap((message) => message.parts);
  const recorded = run.status === "succeeded" ? run.result : null;
  const found = parts.findLastIndex(
    (part) =>
      recorded !== null &&
      part.type === "text" &&
      isResult(part.text, recorded),
  );
  const whole = parts[found];
  return {
    instructions: isFromStart && told ? textOf(told) : null,
    result: whole?.type === "text" ? whole.text : recorded,
    steps: parts.flatMap((part, index): ChainRow[] => {
      if (index === found) return [];
      // Thinking isn't something it did.
      if (part.type === "reasoning") return [];
      if (part.type === "text") return sayText(part.text, index);
      const row = toChainRow(part, index, labels);
      return row ? [row] : [];
    }),
  };
}

// A line that opens or closes a block of code.
const FENCE = /^[ \t]*(?:`{3,}[^`\n]*|~{3,}.*)$/m;

/** On one line, with code as it was written. What is nothing but marks stays as
 *  it is. */
function toPlainText(markdown: string) {
  const line = markdown
    .split(FENCE)
    .map((text, index) =>
      index % 2 === 0 ? stripMarkdownForSpeech(text) : text,
    )
    .join(" ");
  return toOneLine(line) || toOneLine(markdown);
}

function toOneLine(text: string) {
  return text.replace(/\s+/g, " ").trim();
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
