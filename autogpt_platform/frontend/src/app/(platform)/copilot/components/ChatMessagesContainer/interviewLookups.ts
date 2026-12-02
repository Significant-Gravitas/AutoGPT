import type { ToolUIPart } from "ai";
import { extractClarifyingQuestions } from "../../tools/clarifying-questions";
import { extractToolName } from "../../tools/GenericTool/helpers";
import { asObject } from "../ToolChain/resultHelpers";
import type { MessagePart } from "./helpers";

const LOOKUP_TOOLS = new Set(["web_fetch", "find_capability"]);

export function isInterviewLookupPart(part: MessagePart) {
  return (
    part.type.startsWith("tool-") &&
    LOOKUP_TOOLS.has(extractToolName(part as ToolUIPart))
  );
}

function hostOf(url: unknown) {
  if (typeof url !== "string" || !url.trim()) return null;
  const typed = url.trim();
  try {
    const withScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(typed)
      ? typed
      : `https://${typed}`;
    return new URL(withScheme).hostname.replace(/^www\./, "") || null;
  } catch {
    return null;
  }
}

function isRefused(tool: ToolUIPart) {
  if (tool.state === "output-error") return true;
  if (tool.state !== "output-available") return false;
  return asObject(tool.output)?.type === "error";
}

// A question card an interview shows: Otto's question, or the answer to it.
// A failed one shows nothing, and neither does an answered call that asked
// no question.
export function isInterviewQuestionPart(part: MessagePart) {
  if (part.type !== "tool-ask_question") return false;
  const tool = part as ToolUIPart;
  if (isRefused(tool)) return false;
  if (tool.state !== "output-available") return true;
  return extractClarifyingQuestions(tool).length > 0;
}

// The one line an interview shows for a lookup, or null for none: a refused
// or failed lookup. A page read names its host only once read, from the
// address the result carries.
export function interviewLookupLine(part: MessagePart) {
  const tool = part as ToolUIPart;
  if (isRefused(tool)) return null;
  const isDone = tool.state === "output-available";
  if (extractToolName(tool) === "web_fetch") {
    if (!isDone) return "Reading your page…";
    const host = hostOf(asObject(tool.output)?.url);
    return host ? `Read ${host}` : null;
  }
  return isDone ? "Checked your tools" : "Checking your tools…";
}
