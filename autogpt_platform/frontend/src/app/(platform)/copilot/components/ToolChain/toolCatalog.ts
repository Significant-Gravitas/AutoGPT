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
): {
  category: ChainCategory;
  text: string;
  emptyResult?: true;
  fullText?: string;
} | null {
  const meta =
    (tasksOn ? TASKS_ON_CATALOG[toolName] : undefined) ??
    COPILOT_TOOL_CATALOG[toolName];
  if (!meta) return null;
  const inputObj =
    input && typeof input === "object" ? (input as ToolInput) : {};
  const shown = catalogText(meta, inputObj, state, context);
  const full =
    context.subjectLimit === undefined
      ? catalogText(meta, inputObj, state, {
          ...context,
          subjectLimit: Infinity,
        })
      : shown;
  return {
    category: meta.category,
    text: shown.text,
    ...(shown.emptyResult && { emptyResult: true }),
    ...(full.text !== shown.text && { fullText: full.text }),
  };
}

function catalogText(
  meta: ToolMeta,
  input: ToolInput,
  state: "running" | "done" | "error",
  context: ToolDisplayContext,
) {
  const subject = meta.subject?.(input, context) ?? null;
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
  return { text, emptyResult };
}
