import { humanizeCronExpression } from "@/lib/cron-expression-utils";
import { looksLikeMarkdown } from "@/lib/markdown-detection";
import { hidesTextWhenRendered } from "@/lib/markdown-hidden-text";

export const REDACTED = "[redacted]";
export const MAX_FIELDS = 6;
export const CLAMP_LINES = 3;
export const CLAMP_CHARS = 280;
export const ARRAY_SHOWN = 3;
export const ARRAY_MAX = 5;
// The hidden-text check and the renderer each parse the text, and a table's
// parse grows with the square of its rows, so text with more lines keeps its
// whitespace as written instead of costing the card seconds to draw. Real
// long bodies (a 469-line newsletter) stay well under it.
export const FORMATTED_MAX_LINES = 600;

// Arguments whose value is the content, shown as code rather than prose.
const CODE_KEYS = new Set(["command", "code", "script", "source", "sql"]);

export type FieldKind =
  | "secret"
  | "code"
  | "long"
  | "short"
  | "list"
  | "object"
  | "json";

export interface FieldSpec {
  key: string;
  label: string;
  // How the value is worded, from the tool's schema; anything else shows as is.
  format?: string | null;
}

// What an id argument names, resolved by the server when the call was held.
export interface Reference {
  key: string;
  entity: string;
  id: string;
  name: string | null;
  href: string | null;
  // The hover card: the thing's family, its own prose, and short facts.
  kind: string | null;
  description: string | null;
  meta: Fact[];
  avatarURL: string | null;
  avatarColor: string | null;
  skills: string[];
  summary: string | null;
}

// A card fact: `text` as stored, or a cadence or time the card words for the viewer.
export interface Fact {
  text: string;
  cron: string | null;
  label: string | null;
  at: string | null;
}

// A cadence the card cannot word falls back to the stored text, unless that
// text is the cron itself (rows written before the server worded it).
export function factText(fact: Fact) {
  if (!fact.cron) return fact.text;
  const worded = cronText(fact.cron);
  if (worded) return worded;
  return fact.text.includes(fact.cron) ? "" : fact.text;
}

// The time a labelled fact names, which the card words relative to now.
export function factTime(fact: Fact) {
  if (fact.cron || !fact.label || !fact.at) return null;
  const at = new Date(fact.at);
  return Number.isNaN(at.getTime()) ? null : at;
}

// The facts a card shows: those with a time or some text to read.
export function shownFacts(facts: Fact[]) {
  return facts.filter((fact) => Boolean(factTime(fact) || factText(fact)));
}

// The library's wording; a shape it cannot word comes back as the cron itself.
function cronText(cron: string) {
  try {
    const text = humanizeCronExpression(cron);
    return text.startsWith("Cron Expression:") ? null : text;
  } catch {
    return null;
  }
}

// A schedule is shown only in words: one these formats cannot word is left out.
export function isScheduleFormat(format: string | null | undefined) {
  return format === "cron" || format === "seconds";
}

export function formattedText(
  format: string | null | undefined,
  value: unknown,
) {
  if (format === "seconds" && typeof value === "number" && value >= 0)
    return durationText(value);
  if (format !== "cron") return null;
  const crons = Array.isArray(value) ? value : [value];
  const texts = crons.map((cron) =>
    typeof cron === "string" ? cronText(cron) : null,
  );
  return texts.every(Boolean) ? listText(texts) : null;
}

const UNITS = [
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
  ["second", 1],
] as const;

// The two largest units, the smaller one rounded: 183420 is "2 days 3 hours".
function durationText(seconds: number) {
  const at = UNITS.findIndex(([, size]) => seconds >= size);
  if (at === -1 || at === UNITS.length - 1)
    return unitText(Math.round(seconds), "second");
  const [big, bigSize] = UNITS[at];
  const [small, smallSize] = UNITS[at + 1];
  const total = Math.round(seconds / smallSize);
  const perBig = bigSize / smallSize;
  const rest = total % perBig;
  const head = unitText(Math.floor(total / perBig), big);
  return rest ? `${head} ${unitText(rest, small)}` : head;
}

function unitText(count: number, unit: string) {
  return `${count} ${unit}${count === 1 ? "" : "s"}`;
}

export function fieldKind(key: string, value: unknown): FieldKind {
  if (value === REDACTED) return "secret";
  if (Array.isArray(value)) {
    return value.every(isScalar) ? "list" : "json";
  }
  if (value && typeof value === "object") {
    return Object.values(value).every(
      (v) => isScalar(v) || (Array.isArray(v) && v.every(isScalar)),
    )
      ? "object"
      : "json";
  }
  const text = String(value);
  if (CODE_KEYS.has(key) || key.endsWith("_code")) return "code";
  if (text.length > CLAMP_CHARS || lineCount(text) > CLAMP_LINES) return "long";
  return "short";
}

interface VisibleKeysArgs {
  keys: string[];
  values: Record<string, unknown>;
  hiddenKeys: string[];
  // Show ids when nothing else would tell this call from another.
  idsWhenAlone: boolean;
  references?: Reference[];
  // The arguments the server says the card shows, in order; null on a row
  // written before it said so.
  shown?: string[] | null;
}

export function visibleKeys({
  keys,
  values,
  hiddenKeys,
  idsWhenAlone,
  references = [],
  shown = null,
}: VisibleKeysArgs) {
  if (shown) return shownKeys(shown, values, hiddenKeys, references);
  const present = [...new Set(keys)].filter(
    (key) => !hiddenKeys.includes(key) && hasValue(values[key]),
  );
  // An id argument the server looked up is shown whatever it found: its names,
  // or the raw ids when none resolved, even beside a named headline.
  const referenced = new Set(references.map((ref) => ref.key));
  const named = present.filter((key) => !isIdKey(key) || referenced.has(key));
  return named.length > 0 || !idsWhenAlone ? named : present;
}

// An id shows only as a name it resolved to, never as itself.
function shownKeys(
  shown: string[],
  values: Record<string, unknown>,
  hiddenKeys: string[],
  references: Reference[],
) {
  const named = new Set(
    references.filter((ref) => ref.name).map((ref) => ref.key),
  );
  return [...new Set(shown)].filter(
    (key) =>
      !hiddenKeys.includes(key) &&
      hasValue(values[key]) &&
      (!isIdKey(key) || named.has(key)),
  );
}

export function isIdKey(key: string) {
  return /(^|_)ids?$/.test(key);
}

function hasValue(value: unknown) {
  if (value === null || value === undefined || value === "") return false;
  if (value === false) return false;
  if (Array.isArray(value)) return value.length > 0;
  if (typeof value === "object") return Object.keys(value).length > 0;
  return true;
}

export function listText(values: unknown[]) {
  if (values.length <= ARRAY_MAX) return values.map(String).join(", ");
  return `${values.slice(0, ARRAY_SHOWN).map(String).join(", ")} +${values.length - ARRAY_SHOWN} more`;
}

export function scalarText(value: unknown) {
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return String(value);
}

export function lineCount(text: string) {
  return text.split("\n").length;
}

// Markdown-looking text renders formatted, unless formatting would hide part
// of it (what is approved must all be on screen) or it has too many lines to
// parse quickly.
export function formatsAsMarkdown(text: string) {
  // Lines as the parser counts them: a carriage return alone ends one too.
  if (text.split(/\r\n|\r|\n/).length > FORMATTED_MAX_LINES) return false;
  return looksLikeMarkdown(text) && !hidesTextWhenRendered(text);
}

export function humanize(key: string) {
  const words = key
    .replace(/_/g, " ")
    .replace(
      /([a-z])([A-Z])/g,
      (_, a: string, b: string) => `${a} ${b.toLowerCase()}`,
    )
    .trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function isScalar(value: unknown) {
  return (
    value === null || ["string", "number", "boolean"].includes(typeof value)
  );
}
