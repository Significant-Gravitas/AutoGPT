import type { HeldFrom } from "@/app/api/__generated__/models/heldFrom";
import {
  cellText,
  rowText,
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
  /** "wrote" and "after you set", a link's "linked this to", a file's "attached". */
  verbs: { wrote: string; set: string };
}

/** The newer value waiting on a cell, or null; a held empty value counts. */
export function heldOf(column: TableColumn, row: TableRow): Held | null {
  // Own keys only: a field named "constructor" would find Object's otherwise.
  if (!Object.hasOwn(row.pending ?? {}, column.field)) return null;
  const from = Object.hasOwn(row.pending_from ?? {}, column.field)
    ? (row.pending_from?.[column.field] ?? null)
    : null;
  const value = row.pending?.[column.field];
  const theirs =
    column.type === "link" ? linkedText(value, from) : cellText(column, value);
  const mine = rowText(column, row);
  return {
    from,
    who: from ? writerName(from) : "Someone",
    theirs,
    mine,
    isShort: theirs.length <= SHORT_CHARS && mine.length <= SHORT_CHARS,
    verbs: heldVerbs(column, theirs, mine),
  };
}

function heldVerbs(column: TableColumn, theirs: string, mine: string) {
  if (column.type === "link") {
    return {
      wrote: theirs ? "linked this to" : "removed the link",
      set: mine ? "after you chose" : "after you removed it",
    };
  }
  if (column.type === "file") {
    return {
      wrote: theirs ? "attached" : "cleared this",
      set: mine ? "after you attached" : "after you cleared it",
    };
  }
  return {
    wrote: theirs ? "wrote" : "cleared this",
    set: mine ? "after you set" : "after you cleared it",
  };
}

/** A held link value's rows by title, or how many when no titles came. */
function linkedText(value: unknown, from: HeldFrom | null) {
  if (from?.titles?.length) return from.titles.join(", ");
  const count = Array.isArray(value) ? value.length : value ? 1 : 0;
  if (!count) return "";
  return count === 1 ? "another row" : `${count} other rows`;
}

export function acceptLabel(held: Held) {
  if (!held.theirs) return "Clear it";
  return held.isShort ? `Use ${held.theirs}` : "Use the newer one";
}

export function keepLabel(held: Held) {
  if (!held.mine) return "Keep it empty";
  return held.isShort ? `Keep ${held.mine}` : "Keep mine";
}

interface Source {
  run_id?: string | null;
  library_agent_id?: string | null;
  session_id?: string | null;
}

/** Where a write came from: a workflow's run, or Otto's or an expert's chat. */
export function sourceLink(source: Source) {
  if (source.library_agent_id && source.run_id) {
    return {
      href: `/library/agents/${source.library_agent_id}?activeTab=runs&activeItem=${source.run_id}`,
      label: "See the run",
    };
  }
  if (source.session_id) {
    return {
      href: `/copilot?sessionId=${encodeURIComponent(source.session_id)}`,
      label: "See the chat",
    };
  }
  return null;
}

/** After a choice the marker is gone: focus goes to the field's own control. */
export function focusControl(container: Element | null) {
  // A cell that marks its control is focused there: a link cell's first button
  // removes a link, and the next Enter would press it.
  const control =
    container?.querySelector<HTMLElement>("[data-cell-control]") ??
    container?.querySelector<HTMLElement>(
      "button, input, textarea, [role=combobox], [role=checkbox]",
    );
  control?.focus();
}

/** Fields with a newer value waiting that *shown* leaves out. */
export function hiddenHeld(row: TableRow, shown: TableColumn[]) {
  const fields = new Set([
    ...Object.keys(row.pending ?? {}),
    ...Object.keys(row.pending_from ?? {}),
  ]);
  return [...fields].filter((f) => !shown.some((c) => c.field === f)).length;
}

/** What the live region says once a choice landed. */
export function chosenText(held: Held, label: string, used: boolean) {
  if (used) return `${label} is now ${held.theirs || "empty"}`;
  return `Kept ${held.mine || "it empty"} for ${label}`;
}

function writerName(from: HeldFrom) {
  if (from.writer_name) return from.writer_name;
  if (from.writer === "otto") return "Otto";
  if (from.writer === "import") return "Your import";
  if (from.writer.startsWith("expert:")) return "Your expert";
  return "A workflow";
}
