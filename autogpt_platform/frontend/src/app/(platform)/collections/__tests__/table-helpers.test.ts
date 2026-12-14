import { heldOf } from "@/app/(platform)/collections/components/CollectionTable/components/HeldValue/helpers";
import {
  cellText,
  editText,
  fieldValue,
  inputType,
  parseInput,
  rowLabel,
  type TableColumn,
  type TableRow,
  webAddress,
} from "@/app/(platform)/collections/components/CollectionTable/helpers";
import { afterEach, expect, test } from "vitest";

// Deleting TZ leaves Node in the last zone set, so restore the zone by name.
const START_ZONE =
  process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
afterEach(() => {
  process.env.TZ = START_ZONE;
});

function row(values: Record<string, unknown>, extra: Partial<TableRow> = {}) {
  return {
    id: "r1",
    values,
    pending: {},
    manual_fields: [],
    written_by: "otto",
    revision: 1,
    created_at: new Date("2026-11-21T09:00:00Z"),
    updated_at: new Date("2026-11-21T09:00:00Z"),
    ...extra,
  } as TableRow;
}

test("a field named like an object method reads as empty when the row lacks it", () => {
  const column: TableColumn = { field: "constructor", type: "text" };

  expect(fieldValue(row({}), "constructor")).toBeUndefined();
  expect(cellText(column, fieldValue(row({}), "constructor"))).toBe("");
  expect(rowLabel([column], row({}))).toBe("this row");
  expect(
    heldOf(column, row({}, { pending: { constructor: "Acme" } }))?.mine,
  ).toBe("");
  expect(fieldValue(row({ constructor: "Acme" }), "constructor")).toBe("Acme");
});

test("a date holding a timestamp edits on the person's clock and saves the same instant", () => {
  process.env.TZ = "Europe/Amsterdam";
  const stamp = "2026-11-22T14:00:00Z";

  expect(inputType("date", stamp)).toBe("datetime-local");
  expect(editText(stamp, "date")).toBe("2026-11-22T15:00");
  expect(parseInput("date", editText(stamp, "date"))).toBe(stamp);
  expect(parseInput("date", "2026-11-22T16:30")).toBe("2026-11-22T15:30:00Z");
  expect(editText("2026-11-22T14:00:30Z", "date")).toBe("2026-11-22T15:00:30");
});

test("a day-only date stays a day", () => {
  expect(inputType("date", "2026-11-22")).toBe("date");
  expect(inputType("date")).toBe("date");
  expect(editText("2026-11-22", "date")).toBe("2026-11-22");
  expect(parseInput("date", "2026-11-22")).toBe("2026-11-22");
});

test.each([
  ["https://oko.example/pricing", "https://oko.example/pricing"],
  [" HTTP://lumen.example ", "HTTP://lumen.example"],
  ["mailto:ap@oko.example", null],
  ["ftp://oko.example/price.csv", null],
  ["oko.example", null],
  [42, null],
])("a url cell links only a web address: %s", (value, linked) => {
  expect(webAddress({ field: "site", type: "url" }, value)).toBe(linked);
  expect(webAddress({ field: "site", type: "text" }, value)).toBeNull();
});
