import { type ToolCategory, truncate } from "../GenericTool/helpers";

export type ChainCategory =
  | ToolCategory
  | "reasoning"
  | "agent-build"
  | "plan"
  | "block"
  | "memory"
  | "folder"
  | "schedule"
  | "trigger"
  | "preset"
  | "chat"
  | "mcp"
  | "docs"
  | "skill"
  | "integration"
  | "feature"
  | "question"
  | "team"
  | "info"
  | "narration";

export type ToolInput = Record<string, unknown>;

export interface ToolDisplayContext {
  displayName?: unknown;
  output?: unknown;
  /** Cap on a quoted subject; Infinity keeps the whole value for the hover. */
  subjectLimit?: number;
}

export interface ToolMeta {
  category: ChainCategory;
  running: string;
  done: string;
  /** Appended to the done label when a lookup finds nothing ("none yet"). */
  empty?: string;
  /** Replaces the done label when the tool answers `no_results`: it said why
   *  it did not do the work, so the done label would claim it did. */
  declined?: string;
  subject?: (input: ToolInput, context: ToolDisplayContext) => string | null;
}

export function strField(input: ToolInput, key: string): string | null {
  const value = input[key];
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

export function quoted(
  input: ToolInput,
  key: string,
  maxLen = 50,
  context: ToolDisplayContext = {},
): string | null {
  return quotedName(strField(input, key), context.subjectLimit ?? maxLen);
}

export function quotedName(
  value: string | null,
  maxLen = 50,
  context: ToolDisplayContext = {},
): string | null {
  return value ? `"${truncate(value, context.subjectLimit ?? maxLen)}"` : null;
}
