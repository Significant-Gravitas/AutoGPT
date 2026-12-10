export type ValueKind = "string" | "number" | "boolean" | "json";

/**
 * The field an array item with no declared type gets, from the value it holds:
 * a string, number or boolean gets a field of that type, as rjsf gives a
 * free-form object's values, and an object or array is edited as JSON, as
 * other untyped values nested in a list are. An empty item has no kind.
 */
export function getValueKind(value: unknown): ValueKind | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value === "number") return "number";
  if (typeof value === "boolean") return "boolean";
  if (typeof value === "object") return "json";
  return "string";
}
