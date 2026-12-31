import { asObject, isEmptyResult } from "./resultHelpers";
import { AGENT_TOOL_CATALOG } from "./toolCatalog.agent";
import { PLATFORM_TOOL_CATALOG } from "./toolCatalog.platform";
import type {
  ChainCategory,
  ToolDisplayContext,
  ToolInput,
  ToolLabel,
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
  context: ToolDisplayContext,
): {
  category: ChainCategory;
  text: string;
  emptyResult?: true;
  declined?: true;
  fullText?: string;
} | null {
  const meta = COPILOT_TOOL_CATALOG[toolName];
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
    ...(shown.declined && { declined: true }),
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
  const declined =
    state === "done" &&
    !!meta.declined &&
    asObject(context.output)?.type === "no_results";
  const emptyResult =
    state === "done" &&
    !declined &&
    !!meta.empty &&
    isEmptyResult(context.output);
  const running = labelText(meta.running, context);
  const done = labelText(meta.done, context);
  const text =
    state === "running"
      ? `${running}${suffix}…`
      : state === "error"
        ? `Failed while ${running.charAt(0).toLowerCase()}${running.slice(1)}${suffix}`
        : declined
          ? `${meta.declined}${suffix}`
          : emptyResult
            ? `${done}${suffix} – ${meta.empty}`
            : `${done}${suffix}`;
  return { text, emptyResult, declined };
}

function labelText(label: ToolLabel, { labels }: ToolDisplayContext) {
  return typeof label === "string" ? label : label(labels);
}
