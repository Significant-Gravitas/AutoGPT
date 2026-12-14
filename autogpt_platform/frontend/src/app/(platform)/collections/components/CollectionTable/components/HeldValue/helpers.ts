import type { HeldFrom } from "@/app/api/__generated__/models/heldFrom";
import {
  cellText,
  fieldValue,
  type TableColumn,
  type TableRow,
} from "../../helpers";

// A value this long reads badly inside a sentence or on a button.
const SHORT_CHARS = 28;

export interface Held {
  /** Null for a value held before its writer was recorded. */
  from: HeldFrom | null;
  who: string;
  theirs: string;
  mine: string;
  isShort: boolean;
}

/** The newer value waiting on a cell, or null; a held empty value counts. */
export function heldOf(column: TableColumn, row: TableRow): Held | null {
  // Own keys only: a field named "constructor" would find Object's otherwise.
  if (!Object.hasOwn(row.pending ?? {}, column.field)) return null;
  const from = Object.hasOwn(row.pending_from ?? {}, column.field)
    ? (row.pending_from?.[column.field] ?? null)
    : null;
  const theirs = cellText(column, row.pending?.[column.field]);
  const mine = cellText(column, fieldValue(row, column.field));
  return {
    from,
    who: from ? writerName(from) : "Someone",
    theirs,
    mine,
    isShort: theirs.length <= SHORT_CHARS && mine.length <= SHORT_CHARS,
  };
}

/** "Invoice intake wrote" and "after you set", by emptiness. */
export function heldVerbs(held: Held) {
  return {
    wrote: held.theirs ? "wrote" : "cleared this",
    set: held.mine ? "after you set" : "after you cleared it",
  };
}

export function acceptLabel(held: Held) {
  if (!held.theirs) return "Clear it";
  return held.isShort ? `Use ${held.theirs}` : "Use the newer one";
}

export function keepLabel(held: Held) {
  if (!held.mine) return "Keep it empty";
  return held.isShort ? `Keep ${held.mine}` : "Keep mine";
}

/** What the live region says once a choice landed. */
export function chosenText(held: Held, label: string, used: boolean) {
  if (used) return `${label} is now ${held.theirs || "empty"}`;
  return `Kept ${held.mine || "it empty"} for ${label}`;
}

function writerName(from: HeldFrom) {
  if (from.writer_name) return from.writer_name;
  if (from.writer === "otto") return "Otto";
  if (from.writer.startsWith("expert:")) return "Your expert";
  return "A workflow";
}
