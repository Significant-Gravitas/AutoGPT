import type { CollectionRowRecord } from "@/app/api/__generated__/models/collectionRowRecord";
import type { Condition } from "@/app/api/__generated__/models/condition";
import type { FieldType } from "@/app/api/__generated__/models/fieldType";
import type { LinkRef } from "@/app/api/__generated__/models/linkRef";
import type { PageTableColumn } from "@/app/api/__generated__/models/pageTableColumn";
import { withUnit } from "@/lib/number-unit";

export type TableColumn = PageTableColumn;
export type TableRow = CollectionRowRecord;

/** A row's cell as text; a link shows the titles of the rows it names. */
export function rowText(column: TableColumn, row: TableRow): string {
  if (column.type === "link") {
    return linkedRows(row, column.field)
      .map((ref) => ref.title)
      .join(", ");
  }
  return cellText(column, fieldValue(row, column.field));
}

export function linkedRows(row: TableRow, field: string): LinkRef[] {
  return own(row.links, field) ?? [];
}

/** A cell as text, the way the table shows it when it is not being edited. */
export function cellText(column: TableColumn, value: unknown): string {
  if (value === null || value === undefined || value === "") return "";
  if (column.type === "checkbox") return value ? "Yes" : "No";
  if (Array.isArray(value)) return value.map(String).join(", ");
  if (column.type === "number" && typeof value === "number") {
    return withUnit(
      Number.isInteger(value)
        ? value.toLocaleString("en-US")
        : value.toLocaleString("en-US", { maximumFractionDigits: 2 }),
      column.unit,
    );
  }
  if (column.type === "url" && typeof value === "string") return hostOf(value);
  return String(value);
}

/** "INV-2003": the row as its first column names it. */
export function rowLabel(columns: TableColumn[], row: TableRow) {
  return (columns[0] ? rowText(columns[0], row) : "") || "this row";
}

/** A row's own value for *field*: a field named "constructor" must not find Object's. */
export function fieldValue(row: TableRow, field: string): unknown {
  return own(row.values, field);
}

/** A value read one link away ("company.domain"), by the same own-key rule. */
export function hopValue(row: TableRow, path: string): unknown {
  return own(row.hops, path);
}

/** "1 update waiting", "7 updates waiting". */
export function waitingText(count: number) {
  if (count === 0) return "No updates waiting";
  return `${count.toLocaleString("en-US")} ${count === 1 ? "update" : "updates"} waiting`;
}

/** What a person typed, as the value the store converts. */
export function parseInput(type: FieldType, text: string): unknown {
  const trimmed = text.trim();
  if (!trimmed) return null;
  if (type === "multi_select") return splitOptions(trimmed);
  if (type === "date" && LOCAL_DATE_TIME.test(trimmed)) {
    return utcTimestamp(trimmed);
  }
  return trimmed;
}

/** The text an edit box starts with. */
export function editText(value: unknown, type?: FieldType): string {
  if (value === null || value === undefined) return "";
  if (type === "date" && hasTime(value)) return localDateTime(value);
  if (Array.isArray(value)) {
    return value.map((option) => quoteOption(String(option))).join(", ");
  }
  return String(value);
}

/** A date field can hold a timestamp, which a day-only box would show as empty. */
export function inputType(type: FieldType, value?: unknown) {
  if (type === "number") return "number" as const;
  if (type === "date") {
    return hasTime(value) ? ("datetime-local" as const) : ("date" as const);
  }
  if (type === "url") return "url" as const;
  if (type === "email") return "email" as const;
  return "text" as const;
}

/** The section's stored filter plus the chips a person flipped, as the rows route takes it. */
export function whereParam(
  filter: Condition[],
  chipField: string | null,
  chips: string[],
): string | undefined {
  const withChips = chipField && chips.length ? { [chipField]: chips } : {};
  if (!filter.length && !Object.keys(withChips).length) return undefined;
  return JSON.stringify({ conditions: filter, chips: withChips });
}

/** The first select column: its options are the chips above the table. */
export function chipColumn(columns: TableColumn[]): TableColumn | null {
  return columns.find((c) => c.type === "select" && c.options?.length) ?? null;
}

export function isNumeric(column: TableColumn) {
  return column.type === "number";
}

// An option can hold a comma ("Acme, Inc"); quoted as in CSV, it stays one option.
function quoteOption(option: string) {
  return /[,"]/.test(option) ? `"${option.replace(/"/g, '""')}"` : option;
}

function splitOptions(text: string): string[] {
  const options: string[] = [];
  let current = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted && char === '"' && text[i + 1] === '"') {
      current += '"';
      i++;
    } else if (char === '"' && (quoted || !current.trim())) {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      options.push(current.trim());
      current = "";
    } else {
      current += char;
    }
  }
  options.push(current.trim());
  return options.filter(Boolean);
}

// The form a datetime-local box gives: the person's own clock, no zone.
const LOCAL_DATE_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/;

function hasTime(value: unknown): value is string {
  return typeof value === "string" && /^\d{4}-\d{2}-\d{2}T/.test(value);
}

function localDateTime(stamp: string) {
  const moment = new Date(stamp);
  if (Number.isNaN(moment.getTime())) return stamp;
  const pad = (n: number) => String(n).padStart(2, "0");
  const day = `${moment.getFullYear()}-${pad(moment.getMonth() + 1)}-${pad(moment.getDate())}`;
  const time = `${pad(moment.getHours())}:${pad(moment.getMinutes())}`;
  const seconds = moment.getSeconds() ? `:${pad(moment.getSeconds())}` : "";
  return `${day}T${time}${seconds}`;
}

function utcTimestamp(local: string) {
  const moment = new Date(local);
  if (Number.isNaN(moment.getTime())) return local;
  return moment.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function own<T>(record: Record<string, T> | undefined, key: string) {
  return record && Object.hasOwn(record, key) ? record[key] : undefined;
}

function hostOf(url: string) {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}
