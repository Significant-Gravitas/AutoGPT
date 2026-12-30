import { asObject, NOTHING_FOUND } from "../ToolChain/resultHelpers";

/** With tasks on, a part of the task (Otto's helper run, or the SDK's own)
 *  is named by what happened to it and by its title, never by its prompt,
 *  an id, or a word for how the platform runs it. */

export type SubWorkKind = "start" | "result";
export type SubWorkPhase =
  | "running"
  | "background"
  | "still-running"
  | "done"
  | "stopped"
  | "error";

export const SUB_WORK_NAME = "A part of the task";
export const SUB_WORK_WAITING =
  "This part of the task hasn't finished yet. Its result will appear here when it's done.";
export const SUB_WORK_BACKGROUND =
  "This part of the task is running in the background.";

const TITLE_WORDS = 8;
const TITLE_CHARS = 60;
// What names how the platform runs the work: code, a file or block
// reference, a tool it is run through, a tool name, an id, a platform word.
const NOT_PLAIN =
  /`|@@agptfile:|\b(?:block|tool|workflow):\S|\bvia\s+run_\w+|\w_\w|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b(?:subtasks?|sub-sessions?|blocks?|sandbox(?:es)?)\b/i;

/** A title the model gave a part of the task, when it reads plain: up to 8
 *  words and 60 characters. Anything else names no title. */
export function plainTitle(value: unknown): string | null {
  if (typeof value !== "string" || NOT_PLAIN.test(value)) return null;
  const words = value.trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return null;
  const cut = words.length > TITLE_WORDS;
  const line = words
    .slice(0, TITLE_WORDS)
    .join(" ")
    .replace(/[.,;:]+$/, "");
  if (line.length > TITLE_CHARS)
    return `${line.slice(0, TITLE_CHARS).trimEnd()}…`;
  return cut ? `${line}…` : line;
}

/** The title of a part of the task: run_sub_session's `title`, or the SDK
 *  helper's short `description`. Never its prompt. */
export function subWorkTitle(input: unknown): string | null {
  if (!input || typeof input !== "object") return null;
  const args = input as Record<string, unknown>;
  return plainTitle(args.title) ?? plainTitle(args.description);
}

/** Where a part of the task is, from its call's state and result. */
export function subWorkPhase(
  kind: SubWorkKind,
  state: string,
  output: unknown,
): SubWorkPhase {
  if (state === "output-error") return "error";
  if (state !== "output-available") return "running";
  const out = asObject(output) ?? {};
  const status = typeof out.status === "string" ? out.status : "";
  if (out.type === "error" || status === "error") return "error";
  if (status === "cancelled") return "stopped";
  if (kind === "start") {
    if (
      out.isAsync === true ||
      status === "async_launched" ||
      typeof out.background_task_id === "string"
    )
      return "background";
  } else if (
    out.retrieval_status === "timeout" ||
    out.retrieval_status === "not_ready"
  ) {
    return "still-running";
  }
  return status === "running" || status === "queued" ? "still-running" : "done";
}

// The text the CLI gives the model when the backend has no result of the
// tool's own: the helper's report, then its id and usage; or a check's
// fields, each in its own tag, its output being the helper's transcript.
const REPORT_TRAILER = /agentId: \S+ \(for resuming/;
const CHECK_OUTPUT = /<output>([\s\S]*?)<\/output>/;

function reportText(value: unknown): string | null {
  if (typeof value === "string") return value.trim() || null;
  if (!Array.isArray(value)) return null;
  const texts = value.flatMap((block) => {
    const text = asObject(block)?.text;
    return typeof text === "string" && text.trim() ? [text.trim()] : [];
  });
  return texts.length > 0 ? texts.join("\n\n") : null;
}

function lastReport(transcript: unknown): string | null {
  if (typeof transcript !== "string") return null;
  for (const line of transcript.split("\n").reverse()) {
    const entry = asObject(line);
    if (entry?.type !== "assistant") continue;
    const text = reportText(asObject(entry.message)?.content);
    if (text) return text;
  }
  return null;
}

function reportFromModelText(text: string): string | null {
  const checked = CHECK_OUTPUT.exec(text);
  if (checked) return lastReport(checked[1]);
  const trailer = REPORT_TRAILER.exec(text);
  return trailer ? reportText(text.slice(0, trailer.index)) : null;
}

/** What the SDK's own helper run came back with: its report, never its id,
 *  prompt, usage or the rest of its transcript. */
export function subWorkReport(output: unknown): string | null {
  const out = asObject(output);
  if (!out)
    return typeof output === "string" ? reportFromModelText(output) : null;
  const task = asObject(out.task);
  return task
    ? lastReport(task.result ?? task.output)
    : reportText(out.content);
}

/** What an opened row of the SDK's own helper run shows. */
export function subWorkBody(kind: SubWorkKind, output: unknown): string {
  const phase = subWorkPhase(kind, "output-available", output);
  if (phase === "background") return SUB_WORK_BACKGROUND;
  if (phase === "still-running") return SUB_WORK_WAITING;
  return subWorkReport(output) ?? NOTHING_FOUND;
}

/** The row's line for a part of the task. */
export function subWorkLine(
  kind: SubWorkKind,
  phase: SubWorkPhase,
  title: string | null,
): string {
  if (phase === "error") return `${SUB_WORK_NAME} failed`;
  if (phase === "stopped") return `${SUB_WORK_NAME} was stopped`;
  if (phase === "still-running") return `${SUB_WORK_NAME} is still running…`;
  if (kind === "result")
    return phase === "running"
      ? "Checking on a part of the task…"
      : `${SUB_WORK_NAME} came back`;
  const named = title ? `“${title}”` : null;
  if (phase === "running")
    return named ? `Working on ${named}…` : "Starting a part of the task…";
  if (phase === "background")
    return named
      ? `Started ${named} in the background`
      : "Started a part of the task in the background";
  return named ? `Finished ${named}` : "Finished a part of the task";
}

/** The title of a part of the task's accordion. */
export function subWorkHeading(kind: SubWorkKind, phase: SubWorkPhase) {
  if (phase === "error") return `${SUB_WORK_NAME} failed`;
  if (phase === "stopped") return `${SUB_WORK_NAME} was stopped`;
  if (kind === "result")
    return phase === "still-running"
      ? `${SUB_WORK_NAME} is still running`
      : `${SUB_WORK_NAME} came back`;
  if (phase === "still-running") return `${SUB_WORK_NAME} is still running`;
  return phase === "background"
    ? "Started a part of the task in the background"
    : "Finished a part of the task";
}
