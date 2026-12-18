import type { CollectionInfo } from "@/app/api/__generated__/models/collectionInfo";
import type { RowChange } from "@/app/api/__generated__/models/rowChange";
import { expect, test } from "vitest";
import type { TableColumn, TableRow } from "../CollectionTable/helpers";
import { changeLines, rowTitle } from "./helpers";

const PARTNERS = { field: "partners", type: "link", many: true } as TableColumn;

test("a row is named by its title field before its key, whatever the field order", () => {
  const info = { title_field: "name", key_field: "code" } as CollectionInfo;
  const columns = [
    { field: "code", type: "text" },
    { field: "name", type: "text" },
  ] as TableColumn[];
  const row = {
    key: "C-7",
    values: { code: "C-7", name: "Acme" },
  } as unknown as TableRow;

  expect(rowTitle(info, columns, row)).toBe("Acme");
});

test("a cleared link names only the rows that were deleted", () => {
  const change = {
    kind: "link_cleared",
    writer: "user",
    changes: { partners: { old: ["Acme", "Beta"], new: ["Beta"] } },
  } as unknown as RowChange;

  expect(changeLines(change, [PARTNERS])).toEqual([
    "partners no longer links to Acme, which was deleted",
  ]);
});

test("a link that came back names only the rows that were restored", () => {
  const change = {
    kind: "relinked",
    writer: "user",
    changes: {
      partners: {
        old: ["Acme", "Beta", "Cora"],
        new: ["Acme", "Beta", "Cora", "Dune"],
      },
    },
  } as unknown as RowChange;

  expect(changeLines(change, [PARTNERS])).toEqual([
    "partners links to Dune again, which was restored",
  ]);
});

test("a long list of linked rows is shortened like any long value", () => {
  const titles = ["a".repeat(150), "b".repeat(150)];
  const change = {
    kind: "changed",
    writer: "user",
    changes: { partners: { old: null, new: titles } },
  } as unknown as RowChange;

  expect(changeLines(change, [PARTNERS])).toEqual([
    `You changed partners from nothing to ${titles.join(", ").slice(0, 200)}\u2026`,
  ]);
});

test("a value written before its field became a checkbox reads as it was written", () => {
  const change = {
    kind: "changed",
    writer: "workflow:g1",
    changes: { paid: { old: "no", new: true } },
  } as unknown as RowChange;
  const paid = { field: "paid", type: "checkbox" } as TableColumn;

  expect(changeLines(change, [paid])).toEqual([
    "A workflow changed paid from no to Yes",
  ]);
});

test("a changed address shows in full, not only its host", () => {
  const change = {
    kind: "changed",
    writer: "user",
    changes: {
      site: { old: "https://example.com/old", new: "https://example.com/new" },
    },
  } as unknown as RowChange;
  const site = { field: "site", type: "text.url" } as TableColumn;

  expect(changeLines(change, [site])).toEqual([
    "You changed site from https://example.com/old to https://example.com/new",
  ]);
});

test("text kept from before its field became a date reads as it was written", () => {
  const change = {
    kind: "changed",
    writer: "workflow:g1",
    changes: {
      due: { old: "2026-99-99T99:99:99Z", new: "2026-11-17T21:00:00Z" },
    },
  } as unknown as RowChange;
  const due = { field: "due", type: "date", zone: "UTC" } as TableColumn;

  expect(changeLines(change, [due])).toEqual([
    "A workflow changed due from 2026-99-99T99:99:99Z to 2026-11-17 21:00",
  ]);
});
