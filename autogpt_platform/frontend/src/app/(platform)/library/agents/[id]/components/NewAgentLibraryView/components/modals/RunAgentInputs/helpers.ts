import { format, isValid, parse } from "date-fns";
import {
  type BlockIOSubSchema,
  DataType,
  resolveDataType,
} from "@/lib/autogpt-server-api/types";
import { parseNumberInput } from "@/lib/integer-input";

export function getSelectOptions(schema: BlockIOSubSchema) {
  if (!("enum" in schema) || !Array.isArray(schema.enum)) return [];
  return schema.enum.filter((option) => option);
}

const CALENDAR_DATE = /^\d{4}-\d{2}-\d{2}$/;
const TIMESTAMP = /^(\d{4}-\d{2}-\d{2})[T ]\d{2}:\d{2}/;
const MIDNIGHT_TIMESTAMP =
  /^(\d{4}-\d{2}-\d{2})[T ]00:00(?::00(?:\.0+)?)?(?:Z|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)?$/i;

/**
 * The day a Date input holds, as `yyyy-MM-dd`, or "" if it holds none, or
 * holds one that can't be read or doesn't exist (2026-02-30).
 *
 * Before #17305 the form stored the day picked as local midnight in UTC, so
 * 15 March picked in Auckland is `2026-03-14T11:00:00.000Z`. A timestamp at
 * midnight reads as the date written in it, as the backend reads it. Any
 * other reads as the local date at that moment, which is the day picked if it
 * was saved in this timezone.
 */
export function toCalendarDate(value: unknown): string {
  if (typeof value !== "string") return "";
  if (CALENDAR_DATE.test(value)) return existingDay(value);
  const midnight = MIDNIGHT_TIMESTAMP.exec(value);
  if (midnight) return existingDay(midnight[1]);
  const timestamp = TIMESTAMP.exec(value);
  // A day that doesn't exist would roll over into the next month.
  if (!timestamp || !existingDay(timestamp[1])) return "";
  const date = new Date(value);
  return isNaN(date.getTime()) ? "" : format(date, "yyyy-MM-dd");
}

// `day`, a yyyy-MM-dd text, if that day exists, else "".
function existingDay(day: string) {
  return isValid(parse(day, "yyyy-MM-dd", new Date())) ? day : "";
}

// The part of an object schema, such as a workflow's input schema, that names
// its fields and the ones a run needs.
interface ObjectSchema {
  properties?: Record<string, BlockIOSubSchema>;
  required?: unknown;
}

/**
 * Stored inputs with each Date input's value as the day the form shows, so a
 * form seeded from a template or trigger sends that day, not the timestamp it
 * was saved as. A value the field can't show as a day becomes null: kept, it
 * would count as filled while the field shows nothing; dropped, the stored
 * value would come back when a template's inputs are merged over it. Such a
 * template or trigger therefore opens as edited, and saving it clears the
 * value. `schema` is the object schema whose properties the form shows.
 */
export function withCalendarDates(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown> | null | undefined,
): Record<string, unknown> {
  const fields = schema?.properties ?? {};
  return Object.fromEntries(
    Object.entries(values ?? {}).flatMap(
      ([key, value]): [string, unknown][] => {
        if (!isFieldOf(DataType.DATE, fields, key) || isEmpty(value)) {
          return [[key, value]];
        }
        const day = toCalendarDate(value);
        return [[key, day || null]];
      },
    ),
  );
}

/**
 * A form's values as they are sent: each Date input's as the day it shows
 * (`withCalendarDates`) and each number field's text read as its number
 * (`withNumbersRead`). Every path that sends a form's values reads them
 * through this, so none sends a number field's raw text.
 *
 * `mergedOver` is what the sent values are merged over, as a template's stored
 * inputs are when a task starts from it: a number left empty that it holds is
 * sent as null, since one left out would come back.
 */
export function readFormValues(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown>,
  mergedOver: Record<string, unknown> = {},
): Record<string, unknown> {
  return withNumbersRead(
    schema,
    withDatesRead(schema, withCalendarDates(schema, values), mergedOver),
    mergedOver,
  );
}

/**
 * A Date field keeps its text as typed so an emptied one stays "" over a
 * default; only here is an emptied Date resolved to its schema default, null
 * (when the schema takes null or `mergedOver` holds it), or omitted.
 */
function withDatesRead(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown>,
  mergedOver: Record<string, unknown>,
): Record<string, unknown> {
  const fields = schema?.properties ?? {};
  return Object.fromEntries(
    Object.entries(values).flatMap(([key, value]): [string, unknown][] => {
      if (typeof value !== "string" || !isFieldOf(DataType.DATE, fields, key))
        return [[key, value]];
      const day = toCalendarDate(value);
      if (day) return [[key, day]];
      const fallback = toCalendarDate(defaultOf(fields[key]));
      if (fallback) return [[key, fallback]];
      if (takesNull(fields[key]) || Object.hasOwn(mergedOver, key)) {
        return [[key, null]];
      }
      return [];
    }),
  );
}

/**
 * A number field keeps its text as typed, so an emptied one stays empty and a
 * lone minus stays a minus; only here is the text read as the number it stands
 * for (`parseNumberInput`, which keeps the exact digits of an integer a
 * JavaScript number can't hold). One left empty sends its default. Without a
 * default it sends null where its schema takes null, or where `mergedOver`
 * holds it, and is left out otherwise: the backend checks each value against
 * its block's schema and refuses a null that schema doesn't take. The form
 * refuses a required number left empty first (`emptyRequiredNumbers`). Other
 * values, a number a template stores among them, are sent as they are.
 */
function withNumbersRead(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown>,
  mergedOver: Record<string, unknown>,
): Record<string, unknown> {
  const fields = schema?.properties ?? {};
  return Object.fromEntries(
    Object.entries(values).flatMap(([key, value]): [string, unknown][] => {
      if (typeof value !== "string" || !isFieldOf(DataType.NUMBER, fields, key))
        return [[key, value]];
      const number = parseNumberInput(value);
      if (number !== undefined) return [[key, number]];
      const fallback = defaultOf(fields[key]);
      if (fallback !== undefined && fallback !== null) return [[key, fallback]];
      if (takesNull(fields[key]) || Object.hasOwn(mergedOver, key)) {
        return [[key, null]];
      }
      return [];
    }),
  );
}

/** A number field's placeholder: the default it sends once emptied, if it has
 *  one. */
export function numberPlaceholder(
  schema: BlockIOSubSchema,
  placeholder: string | undefined,
) {
  const fallback = defaultOf(schema);
  if (fallback !== undefined && fallback !== null) return String(fallback);
  return placeholder || "Enter number";
}

// A field's schema default, which an emptied number field sends.
function defaultOf(schema: BlockIOSubSchema): unknown {
  return (schema as { default?: unknown }).default;
}

// Whether a field's schema takes null, as an Optional input's `anyOf` with a
// null member does.
function takesNull(schema: unknown): boolean {
  if (typeof schema !== "object" || schema === null) return false;
  const { type, anyOf, oneOf } = schema as Record<string, unknown>;
  if (type === "null" || (Array.isArray(type) && type.includes("null"))) {
    return true;
  }
  return [anyOf, oneOf].some(
    (members) => Array.isArray(members) && members.some(takesNull),
  );
}

/** The required number fields whose text reads as no number. */
export function emptyRequiredNumbers(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown>,
): string[] {
  const fields = schema?.properties ?? {};
  const required: unknown[] = Array.isArray(schema?.required)
    ? schema.required
    : [];
  return required.filter((key): key is string => {
    if (typeof key !== "string") return false;
    const value = values[key];
    return (
      typeof value === "string" &&
      isFieldOf(DataType.NUMBER, fields, key) &&
      parseNumberInput(value) === undefined
    );
  });
}

/** The required date fields whose text reads as no calendar date. */
export function emptyRequiredDates(
  schema: ObjectSchema | null | undefined,
  values: Record<string, unknown>,
): string[] {
  const fields = schema?.properties ?? {};
  const required: unknown[] = Array.isArray(schema?.required)
    ? schema.required
    : [];
  return required.filter((key): key is string => {
    if (typeof key !== "string") return false;
    const value = values[key];
    return (
      typeof value === "string" &&
      isFieldOf(DataType.DATE, fields, key) &&
      !toCalendarDate(value)
    );
  });
}

/** The toast that asks for the required inputs a form left empty. */
export function missingInputsToast(fields: string[]) {
  return {
    title: "⚠️ Missing required inputs",
    description: `Please provide: ${fields.map((field) => `"${field}"`).join(", ")}`,
    variant: "destructive" as const,
  };
}

function isFieldOf(
  type: DataType,
  fields: Record<string, BlockIOSubSchema>,
  key: string,
) {
  return (
    Object.hasOwn(fields, key) && resolveDataType(fields[key]).type === type
  );
}

function isEmpty(value: unknown) {
  return value === null || value === undefined || value === "";
}
