import type { BlockIOSubSchema } from "@/lib/autogpt-server-api/types";
import { afterEach, describe, expect, it } from "vitest";
import {
  emptyRequiredNumbers,
  toCalendarDate,
  withCalendarDates,
  withNumbersRead,
} from "../helpers";

// Deleting TZ leaves Node in the last zone set, so restore the zone by name.
const START_ZONE =
  process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
afterEach(() => {
  process.env.TZ = START_ZONE;
});

describe("toCalendarDate", () => {
  it.each([
    { value: "2026-03-15", zone: "Pacific/Auckland", day: "2026-03-15" },
    // Each is midnight as written, which the backend reads as 15 March;
    // Los Angeles is still on 14 March at each moment.
    {
      value: "2026-03-15T00:00:00.000Z",
      zone: "America/Los_Angeles",
      day: "2026-03-15",
    },
    {
      value: "2026-03-15T00:00:00+13:00",
      zone: "America/Los_Angeles",
      day: "2026-03-15",
    },
    {
      value: "2026-03-15T00:00",
      zone: "America/Los_Angeles",
      day: "2026-03-15",
    },
    // A two-digit offset is midnight as written too.
    {
      value: "2026-03-15T00:00:00+13",
      zone: "America/Los_Angeles",
      day: "2026-03-15",
    },
    {
      value: "2026-03-15T00:00-08",
      zone: "Pacific/Auckland",
      day: "2026-03-15",
    },
    { value: "2024-02-29", zone: "UTC", day: "2024-02-29" },
    // Local midnight on 15 March, as the run form sent it before #17305.
    {
      value: "2026-03-14T11:00:00.000Z",
      zone: "Pacific/Auckland",
      day: "2026-03-15",
    },
    {
      value: "2026-03-15T07:00:00.000Z",
      zone: "America/Los_Angeles",
      day: "2026-03-15",
    },
    { value: "next Tuesday", zone: "UTC", day: "" },
    { value: "2026", zone: "UTC", day: "" },
    { value: null, zone: "UTC", day: "" },
    { value: 20260315, zone: "UTC", day: "" },
    // Days that don't exist, which would otherwise pass as written or roll
    // over into the next month.
    { value: "2026-02-30", zone: "UTC", day: "" },
    { value: "2026-13-45", zone: "UTC", day: "" },
    { value: "2026-02-29", zone: "UTC", day: "" },
    { value: "2026-02-30T00:00:00Z", zone: "UTC", day: "" },
    { value: "2026-02-30T10:00:00Z", zone: "UTC", day: "" },
    // Offsets that don't exist: hours past 23, minutes past 59.
    { value: "2026-03-15T00:00+99", zone: "UTC", day: "" },
    { value: "2026-03-15T00:00:00+24:00", zone: "UTC", day: "" },
    { value: "2026-03-15T00:00:00+13:60", zone: "UTC", day: "" },
  ])("reads $value in $zone as $day", ({ value, zone, day }) => {
    process.env.TZ = zone;
    expect(toCalendarDate(value)).toBe(day);
  });
});

describe("withCalendarDates", () => {
  const schema: { properties: Record<string, BlockIOSubSchema> } = {
    properties: {
      date: { type: "string", format: "date" },
      optional_date: {
        anyOf: [{ type: "string", format: "date" }, { type: "null" }],
      },
      note: { type: "string" },
    },
  };

  it("reads only a Date input's value as a day", () => {
    process.env.TZ = "Pacific/Auckland";

    expect(
      withCalendarDates(schema, {
        date: "2026-03-14T11:00:00.000Z",
        optional_date: "2026-03-14T11:00:00.000Z",
        note: "2026-03-14T11:00:00.000Z",
        not_in_schema: "2026-03-14T11:00:00.000Z",
        // Named after members every object inherits, not fields.
        constructor: "2026-03-14T11:00:00.000Z",
        toString: "2026-03-14T11:00:00.000Z",
      }),
    ).toEqual({
      date: "2026-03-15",
      optional_date: "2026-03-15",
      note: "2026-03-14T11:00:00.000Z",
      not_in_schema: "2026-03-14T11:00:00.000Z",
      constructor: "2026-03-14T11:00:00.000Z",
      toString: "2026-03-14T11:00:00.000Z",
    });
  });

  // The field shows nothing for these, so they must count as empty, and an
  // explicit null keeps a template's stored value from being merged back in.
  it.each(["soon", "2026-02-30", "2026-13-45", 20260315, { day: 15 }])(
    "seeds a Date input's value it can't show as a day as null: %j",
    (value) => {
      const seeded = withCalendarDates(schema, {
        date: value,
        optional_date: value,
        note: "kept",
      });

      expect(seeded).toStrictEqual({
        date: null,
        optional_date: null,
        note: "kept",
      });
    },
  );

  it.each([null, ""])("keeps an empty Date input's value: %j", (value) => {
    expect(withCalendarDates(schema, { date: value })).toStrictEqual({
      date: value,
    });
  });
});

// A workflow's inputs as its schema has them: AgentNumberInputBlock's, an
// optional integer with its default beside the anyOf (the second written as
// the exact digits the API client reads it as), and two without one.
const numbers = {
  properties: {
    count: {
      anyOf: [{ type: "integer" }, { type: "null" }],
      title: "count",
      default: 10,
    },
    big: {
      anyOf: [{ type: "integer" }, { type: "null" }],
      title: "big",
      default: "9007199254740993",
    },
    ratio: { type: "number", title: "ratio" },
    needed: { type: "integer", title: "needed" },
    note: { type: "string", title: "note" },
  } as Record<string, BlockIOSubSchema>,
  required: ["needed"],
};

describe("withNumbersRead", () => {
  it.each([
    { key: "count", text: "25", sent: 25 },
    { key: "count", text: "-5", sent: -5 },
    { key: "ratio", text: "0.5", sent: 0.5 },
    { key: "big", text: "-9007199254740993", sent: "-9007199254740993" },
    // Left empty: the default, or null, which keeps a template's stored
    // number from being merged back in.
    { key: "count", text: "", sent: 10 },
    { key: "big", text: "", sent: "9007199254740993" },
    { key: "ratio", text: "", sent: null },
  ])("sends $key typed as $text as $sent", ({ key, text, sent }) => {
    expect(withNumbersRead(numbers, { [key]: text })).toStrictEqual({
      [key]: sent,
    });
  });

  it("sends what the form didn't type as it is", () => {
    const values = {
      count: 3,
      big: "9007199254740993",
      note: "25",
      unknown: "7",
      cleared: undefined,
    };

    expect(withNumbersRead(numbers, values)).toStrictEqual(values);
  });
});

describe("emptyRequiredNumbers", () => {
  it.each([
    { values: { needed: "" }, empty: ["needed"] },
    { values: { needed: "7" }, empty: [] },
    { values: { needed: 7 }, empty: [] },
    // Never typed in: the form's own check, or the backend's, has it.
    { values: {}, empty: [] },
    // Optional: its default is sent.
    { values: { count: "" }, empty: [] },
  ])("finds $empty empty in $values", ({ values, empty }) => {
    expect(emptyRequiredNumbers(numbers, values)).toStrictEqual(empty);
  });
});
