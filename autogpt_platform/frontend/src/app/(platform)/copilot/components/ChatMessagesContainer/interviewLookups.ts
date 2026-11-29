import type { ToolUIPart } from "ai";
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

// The one line an interview shows for a lookup, or null for none: a refused
// or failed lookup, or a page whose address has not come in yet.
export function interviewLookupLine(part: MessagePart) {
  const tool = part as ToolUIPart;
  if (isRefused(tool)) return null;
  const isDone = tool.state === "output-available";
  const input = tool.state === "input-streaming" ? null : asObject(tool.input);
  if (extractToolName(tool) === "web_fetch") {
    const host = hostOf(input?.url);
    if (!host) return null;
    return isDone ? `Read ${host}` : `Reading ${host}…`;
  }
  if (!isDone) return "Checking your tools…";
  const service = asObject(tool.output)?.service;
  return typeof service === "string" && service.trim()
    ? `Checked ${service.trim()}`
    : "Checked your tools";
}
