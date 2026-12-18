import type { Condition } from "@/app/api/__generated__/models/condition";
import type { ConditionOp } from "@/app/api/__generated__/models/conditionOp";
import type { FieldType } from "@/app/api/__generated__/models/fieldType";
import { cellText, type TableColumn } from "../CollectionTable/helpers";

export const WRITTEN_BY = "_written_by";

export const WRITERS: { value: string; label: string }[] = [
  { value: "user", label: "you" },
  { value: "import", label: "your imports" },
  { value: "otto", label: "Otto" },
  { value: "expert", label: "an expert" },
  { value: "workflow", label: "a workflow" },
  { value: "rule", label: "a rule" },
];

const NO_VALUE: ConditionOp[] = [
  "empty",
  "not_empty",
  "today",
  "before_today",
  "this_month",
];
const ORDERED: ConditionOp[] = ["is", "gt", "lt", "gte", "lte"];
const BLANK: ConditionOp[] = ["empty", "not_empty"];
const OPS: Record<FieldType, ConditionOp[]> = {
  text: ["is", "is_not", "contains", ...BLANK],
  "text.url": ["is", "is_not", "contains", ...BLANK],
  "text.email": ["is", "is_not", "contains", ...BLANK],
  "text.phone": ["is", "is_not", "contains", ...BLANK],
  select: ["is", "is_not", ...BLANK],
  multi_select: ["is", ...BLANK],
  number: [...ORDERED, ...BLANK],
  date: [
    "is",
    "today",
    "before_today",
    "last_days",
    "next_days",
    "this_month",
    "lt",
    "gt",
    ...BLANK,
  ],
  checkbox: ["is"],
  link: ["is", ...BLANK],
  file: BLANK,
};

/** The operators a field of *type* takes, in the order the menu offers them. */
export function opsFor(type: FieldType | "writer"): ConditionOp[] {
  return type === "writer" ? ["is", "is_not"] : OPS[type];
}

export function needsValue(op: ConditionOp) {
  return !NO_VALUE.includes(op);
}

/** "is more than", "is in the last … days": an operator as a sentence reads it. */
export function opWords(op: ConditionOp, type: FieldType | "writer"): string {
  const dated = type === "date";
  const words: Record<ConditionOp, string> = {
    is: type === "multi_select" ? "has" : type === "link" ? "links to" : "is",
    is_not: "is not",
    contains: "contains",
    gt: dated ? "is after" : "is more than",
    lt: dated ? "is before" : "is less than",
    gte: dated ? "is on or after" : "is at least",
    lte: dated ? "is on or before" : "is at most",
    empty: "is empty",
    not_empty: "is not empty",
    today: "is today",
    before_today: "is before today",
    last_days: "is in the last",
    next_days: "is in the next",
    this_month: "is this month",
  };
  return words[op];
}

/** A condition as the sentence its chip shows: "amount is more than 1,000". */
export function chipText(condition: Condition, columns: TableColumn[]): string {
  if (condition.field === WRITTEN_BY) {
    const writer = WRITERS.find((w) => w.value === condition.value);
    const who = writer?.label ?? String(condition.value);
    return condition.op === "is_not"
      ? `not written by ${who}`
      : `written by ${who}`;
  }
  const column = columns.find((c) => c.field === condition.field);
  const type = column?.type ?? "text";
  const words = `${condition.field} ${opWords(condition.op, type)}`;
  if (!needsValue(condition.op)) return words;
  if (condition.op === "last_days" || condition.op === "next_days") {
    return `${words} ${condition.value} days`;
  }
  const shown = column ? cellText(column, condition.value) : "";
  return `${words} ${shown || String(condition.value ?? "")}`;
}
