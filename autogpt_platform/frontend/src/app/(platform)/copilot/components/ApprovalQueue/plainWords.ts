import {
  fieldKind,
  lineCount,
} from "@/components/organisms/ApprovalFields/helpers";
import { asObject, str } from "../ToolChain/resultHelpers";

// What the code a call runs does, in the words of a model that read it.
export interface PlainWords {
  title: string;
  does: string;
  undo: string;
}

// What a card with the words shows once it is opened: the arguments they speak for,
// and what goes with the code.
export interface Folded {
  fields: string[];
  lines: string[];
}

export function toPlainWords(payload: Record<string, unknown>) {
  const words = asObject(payload.plain_words);
  const folded = asObject(payload.folded) ?? {};
  return {
    plainWords: words && {
      title: str(words, "title") ?? "",
      does: str(words, "does") ?? "",
      undo: str(words, "undo") ?? "",
    },
    plainWordsMissing: !words && !!str(payload, "plain_words_missing"),
    folded: { fields: texts(folded.fields), lines: texts(folded.lines) },
  };
}

export function texts(value: unknown) {
  return Array.isArray(value)
    ? value.filter((text): text is string => typeof text === "string")
    : [];
}

// Where the title stands alone, out of the box that says whose words it is.
export function summaryLine(words: PlainWords) {
  return `Automatic summary: ${words.title}`;
}

export function codeName(args: Record<string, unknown>) {
  return typeof args.command === "string" ? "command" : "code";
}

interface CodeArgs {
  args: Record<string, unknown>;
  clipped: string[];
  folded: Folded;
}

// The server cuts a long one short, and the card then has only its start.
export function codeBelow({ args, clipped, folded }: CodeArgs) {
  const keys = folded.fields.length > 0 ? folded.fields : Object.keys(args);
  const isCut = keys.some((key) => clipped.includes(key));
  return `${isCut ? "start of the" : "exact"} ${codeName(args)}`;
}

export function showCodeLabel({ args, clipped, folded }: CodeArgs) {
  const label = `Show the ${codeName(args)}`;
  if (folded.fields.some((key) => clipped.includes(key)))
    return `${label} (shortened)`;
  const lines = folded.fields
    .filter((key) => fieldKind(key, args[key]) === "code")
    .reduce((sum, key) => sum + lineCount(String(args[key]).trim()), 0);
  return lines > 1 ? `${label} (${lines} lines)` : label;
}
