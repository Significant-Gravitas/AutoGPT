import { heldOf } from "@/app/(platform)/collections/components/CollectionTable/components/HeldValue/helpers";
import {
  cellLink,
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

test("a date holding a timestamp shows and edits on the owner's clock, whatever the browser's", () => {
  process.env.TZ = "America/New_York";
  const due: TableColumn = {
    field: "due",
    type: "date",
    zone: "Europe/Amsterdam",
  };
  const stamp = "2026-11-22T14:00:00Z";

  expect(inputType("date", stamp)).toBe("datetime-local");
  expect(cellText(due, stamp)).toBe("2026-11-22 15:00 GMT+1");
  expect(editText(stamp, due)).toBe("2026-11-22T15:00");
  expect(editText("2026-11-22T14:00:30Z", due)).toBe("2026-11-22T15:00:30");
  // Sent as typed: the store reads a time without a zone in the owner's.
  expect(parseInput("date", "2026-11-22T16:30")).toBe("2026-11-22T16:30");
});

test("a time shows without its zone's name when the browser is in it", () => {
  process.env.TZ = "Europe/Amsterdam";
  const due: TableColumn = {
    field: "due",
    type: "date",
    zone: "Europe/Amsterdam",
  };

  expect(cellText(due, "2026-11-22T14:00:00Z")).toBe("2026-11-22 15:00");
});

test("a day-only date stays a day", () => {
  expect(inputType("date", "2026-11-22")).toBe("date");
  expect(inputType("date")).toBe("date");
  expect(editText("2026-11-22", { field: "due", type: "date" })).toBe(
    "2026-11-22",
  );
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
  const link = cellLink({ field: "site", type: "text.url" }, value);

  expect(link?.href ?? null).toBe(linked);
  expect(cellLink({ field: "site", type: "text" }, value)).toBeNull();
});

test.each([
  ["+31 20 555 0134", "tel:+31205550134"],
  ["(040) 555-0199", "tel:0405550199"],
  ["(+44) 20 7946 0958", "tel:+442079460958"],
  ["", null],
])("a phone cell calls the number it shows: %s", (value, called) => {
  const phone: TableColumn = { field: "phone", type: "text.phone" };

  expect(cellLink(phone, value)?.href ?? null).toBe(called);
  expect(cellText(phone, value)).toBe(value);
  expect(cellLink({ field: "phone", type: "text" }, value)).toBeNull();
});

test("a url, email or phone cell edits in the box its browser keyboard suits", () => {
  expect(inputType("text.url")).toBe("url");
  expect(inputType("text.email")).toBe("email");
  expect(inputType("text.phone")).toBe("tel");
});
