// Kept free of @playwright/test so Vitest can check it without starting one.

/**
 * The workflow ids in a Library list answer, or null when it isn't one. A
 * workflow without a string id makes the whole answer malformed: read as
 * `undefined`, it would reach a comparison and could pass as a known bug.
 */
export function idsInList(body: unknown): string[] | null {
  const agents = (body as { agents?: unknown } | null)?.agents;
  if (!Array.isArray(agents)) return null;
  const ids: string[] = [];
  for (const agent of agents) {
    const id = (agent as { id?: unknown } | null)?.id;
    if (typeof id !== "string" || id === "") return null;
    ids.push(id);
  }
  return ids;
}
