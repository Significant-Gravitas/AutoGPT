import { isEmptyResult } from "./resultHelpers";
import { AGENT_TOOL_CATALOG } from "./toolCatalog.agent";
import { PLATFORM_TOOL_CATALOG } from "./toolCatalog.platform";
import { TASKS_ON_CATALOG } from "./toolCatalog.tasksOn";
import type {
  ChainCategory,
  ToolDisplayContext,
  ToolInput,
  ToolMeta,
} from "./toolCatalog.shared";

export type { ChainCategory } from "./toolCatalog.shared";

export const COPILOT_TOOL_CATALOG: Record<string, ToolMeta> = {
  ...AGENT_TOOL_CATALOG,
  ...PLATFORM_TOOL_CATALOG,
};

export function getCatalogLabel(
  toolName: string,
  input: unknown,
  state: "running" | "done" | "error",
  context: ToolDisplayContext = {},
  tasksOn = false,
): { category: ChainCategory; text: string; emptyResult?: true } | null {
  const meta =
    (tasksOn ? TASKS_ON_CATALOG[toolName] : undefined) ??
    COPILOT_TOOL_CATALOG[toolName];
  if (!meta) return null;
  const subject =
    meta.subject?.(
      input && typeof input === "object" ? (input as ToolInput) : {},
      context,
    ) ?? null;
  const suffix = subject ? ` ${subject}` : "";
  const words = !subject && meta.alone ? meta.alone : meta;
  const emptyResult =
    state === "done" && !!meta.empty && isEmptyResult(context.output);
  const text =
    state === "running"
      ? `${words.running}${suffix}…`
      : state === "error"
        ? `Failed while ${words.running.charAt(0).toLowerCase()}${words.running.slice(1)}${suffix}`
        : emptyResult
          ? `${words.done}${suffix} – ${meta.empty}`
          : `${words.done}${suffix}`;
  return { category: meta.category, text, ...(emptyResult && { emptyResult }) };
}
