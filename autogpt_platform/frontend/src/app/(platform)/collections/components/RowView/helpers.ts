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

// History keeps whole values; a line shows the start of a long one.
const SHOWN_CHARS = 200;

export function rowHref(collectionID: string, rowID: string) {
  return `/collections/${collectionID}/rows/${rowID}`;
}

export function columnsOf(fields: CollectionField[]): TableColumn[] {
  return fields.map((field) => ({
    field: field.name,
    type: field.type,
    options: field.options,
    unit: field.unit,
    target: field.target,
    many: field.many,
    formula: field.formula,
  }));
}

/** The row's name: its title field, else its key, else its first text field. */
export function rowTitle(
  info: CollectionInfo,
  columns: TableColumn[],
  row: TableRow,
) {
  const names = [info.title_field, info.key_field];
  const column =
    columns.find((c) => names.includes(c.field)) ??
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
    library_agent_id: change.ran?.library_agent_id ?? change.library_agent_id,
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
      return `${field} no longer links to ${was}, which was deleted`;
    }
    if (change.kind === "relinked") {
      return `${field} links to ${now} again, which was restored`;
    }
    if (change.kind === "put_back") return `${who} put ${field} back to ${now}`;
    return `${who} changed ${field} from ${was} to ${now}`;
  });
}

function shown(column: TableColumn | undefined, value: unknown) {
  if (value === null || value === undefined || value === "") return "nothing";
  if (column?.type === "link" || column?.type === "file") {
    return Array.isArray(value) ? value.map(String).join(", ") : String(value);
  }
  const text = column ? cellText(column, value) : String(value);
  if (text.length > SHOWN_CHARS) return `${text.slice(0, SHOWN_CHARS)}\u2026`;
  return text || "nothing";
}
