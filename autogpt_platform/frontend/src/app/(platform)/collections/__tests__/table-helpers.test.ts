import { heldOf } from "@/app/(platform)/collections/components/CollectionTable/components/HeldValue/helpers";
import {
  cellText,
  editText,
  fieldValue,
  hopValue,
  inputType,
  linkedRows,
  parseInput,
  rowLabel,
  rowText,
  type TableColumn,
  type TableRow,
} from "@/app/(platform)/collections/components/CollectionTable/helpers";
import { runInputs } from "@/app/(platform)/collections/components/RowButtons/helpers";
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

test("a link or a value one link away named like an object method reads as empty", () => {
  const link: TableColumn = { field: "constructor", type: "link" };
  const empty = row({}, { links: {}, hops: {} });
  const button = {
    label: "Run",
    library_agent_id: "a1",
    graph_id: "g1",
    graph_version: 1,
    inputs: { company: "constructor" },
  };

  expect(linkedRows(empty, "constructor")).toEqual([]);
  expect(rowText(link, empty)).toBe("");
  expect(rowLabel([link], empty)).toBe("this row");
  expect(hopValue(empty, "constructor")).toBeUndefined();
  expect(runInputs(button, empty)).toEqual({ company: null });
  const acme = { id: "r2", title: "Acme" };
  expect(
    rowText(link, row({}, { links: { constructor: [acme] }, hops: {} })),
  ).toBe("Acme");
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
