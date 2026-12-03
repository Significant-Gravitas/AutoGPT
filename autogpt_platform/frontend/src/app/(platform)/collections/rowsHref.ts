import type { Condition } from "@/app/api/__generated__/models/condition";

/** The collection page showing the rows *conditions* list, as filter chips. */
export function rowsHref(collectionID: string, conditions: Condition[]) {
  const page = `/collections/${collectionID}`;
  if (!conditions.length) return page;
  return `${page}?filter=${encodeURIComponent(JSON.stringify(conditions))}`;
}

/** The conditions a `?filter=` carries; anything malformed is ignored. */
export function conditionsFromParam(param: string | null): Condition[] {
  if (!param) return [];
  try {
    const parsed: unknown = JSON.parse(param);
    return Array.isArray(parsed) ? parsed.filter(isCondition) : [];
  } catch {
    return [];
  }
}

function isCondition(value: unknown): value is Condition {
  if (typeof value !== "object" || value === null) return false;
  const { field, op } = value as Record<string, unknown>;
  return typeof field === "string" && typeof op === "string";
}
