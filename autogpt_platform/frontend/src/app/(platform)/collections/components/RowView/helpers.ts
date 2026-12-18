import type { CollectionField } from "@/app/api/__generated__/models/collectionField";
import type { CollectionInfo } from "@/app/api/__generated__/models/collectionInfo";
import type { RowChange } from "@/app/api/__generated__/models/rowChange";
import { sourceLink } from "../CollectionTable/components/HeldValue/helpers";
import {
  cellText,
  rowText,
  type TableColumn,
  type TableRow,
} from "../CollectionTable/helpers";
import { isStoredTime } from "../CollectionTable/times";

// History keeps whole values; a line shows the start of a long one.
const SHOWN_CHARS = 200;

export function rowHref(collectionID: string, rowID: string) {
  return `/collections/${collectionID}/rows/${rowID}`;
}

/** The table's columns; a date column carries *zone*, the owner's, to show times in. */
export function columnsOf(
  fields: CollectionField[],
  zone: string | null,
): TableColumn[] {
  return fields.map((field) => ({
    field: field.name,
    type: field.type,
    options: field.options,
    unit: field.unit,
    target: field.target,
    many: field.many,
    formula: field.formula,
    zone: field.type === "date" ? zone : null,
  }));
}

/** The row's name: its title field, else its key, else its first text field. */
export function rowTitle(
  info: CollectionInfo,
  columns: TableColumn[],
  row: TableRow,
) {
  const column =
    columns.find((c) => c.field === info.title_field) ??
    columns.find((c) => c.field === info.key_field) ??
    columns.find((c) => c.type === "text");
  return (column ? rowText(column, row) : "") || row.key || "Untitled";
}

/** Who wrote a value, a note or a change, as the owner reads it. */
export function writerLabel(writer: string) {
  if (writer === "user") return "You";
  if (writer === "import") return "Your import";
  if (writer === "otto") return "Otto";
  if (writer.startsWith("expert:")) return "Your expert";
  if (writer.startsWith("rule:")) return "A rule";
  return "A workflow";
}

/** The page of the run that made a change, or that a rule started. */
/** The run a change came from, or the rule's run on a rule_ran record, or its chat. */
export function changeSource(change: RowChange) {
  return sourceLink({
    run_id: change.ran?.run_id ?? change.run_id,
    // Resolved when read: a run whose workflow left the library has no page.
    library_agent_id: change.library_agent_id,
    session_id: change.session_id,
  });
}

/** One line per field a change touched, or one line for the whole row. */
export function changeLines(
  change: RowChange,
  columns: TableColumn[],
  who = writerLabel(change.writer),
) {
  if (change.kind === "deleted") return [`${who} deleted ${change.row_title}`];
  if (change.kind === "created") return [`${who} added ${change.row_title}`];
  if (change.kind === "restored")
    return [`${who} restored ${change.row_title}`];
  if (change.ran)
    return [
      `The rule \u201c${change.ran.rule}\u201d ran ${change.ran.workflow}`,
    ];
  return Object.entries(change.changes ?? {}).map(([field, values]) => {
    const column = columns.find((c) => c.field === field);
    const was = shown(column, values.old);
    const now = shown(column, values.new);
    if (change.kind === "held") {
      return `${who} wrote a newer ${field}: ${now}. Yours (${was}) stayed.`;
    }
    if (change.kind === "kept") {
      return `You kept your ${field} (${was}) over ${now}`;
    }
    if (change.kind === "accepted")
      return `You used the newer ${field}: ${now}`;
    if (change.kind === "link_cleared") {
      const gone = linksOnlyIn(values.old, values.new);
      const verb = gone.length === 1 ? "was" : "were";
      return `${field} no longer links to ${shown(column, gone)}, which ${verb} deleted`;
    }
    if (change.kind === "relinked") {
      const back = linksOnlyIn(values.new, values.old);
      const verb = back.length === 1 ? "was" : "were";
      return `${field} links to ${shown(column, back)} again, which ${verb} restored`;
    }
    if (change.kind === "put_back") return `${who} put ${field} back to ${now}`;
    return `${who} changed ${field} from ${was} to ${now}`;
  });
}

/** The linked rows in *links* that *other* doesn't have, each counted once. */
function linksOnlyIn(links: unknown, other: unknown) {
  const kept = asList(other);
  return asList(links).filter((title) => {
    const at = kept.indexOf(title);
    if (at === -1) return true;
    kept.splice(at, 1);
    return false;
  });
}

function asList(value: unknown): unknown[] {
  if (value === null || value === undefined) return [];
  return Array.isArray(value) ? [...value] : [value];
}

function shown(column: TableColumn | undefined, value: unknown) {
  if (value === null || value === undefined || value === "") return "nothing";
  // History keeps values as written: "no" from before a checkbox, a whole address
  // where a cell shows its host, and text from before a date that is no time.
  const text =
    column?.type === "link" || column?.type === "file"
      ? asList(value).map(String).join(", ")
      : column &&
          column.type !== "text.url" &&
          (column.type !== "checkbox" || typeof value === "boolean") &&
          !isInvalidTime(value)
        ? cellText(column, value)
        : String(value);
  if (text.length > SHOWN_CHARS) return `${text.slice(0, SHOWN_CHARS)}\u2026`;
  return text || "nothing";
}

function isInvalidTime(value: unknown) {
  return isStoredTime(value) && Number.isNaN(Date.parse(value));
}
