// Unsaved work an account leaves in this browser: the Raise wizard's answers,
// the id of the builder's unsaved workflow, and the builder's autosaved
// drafts. Each draft records who wrote it and is only restored for them, and
// a sign-out clears them so the next account on this browser starts clean.

export const RAISE_DRAFT_STORAGE_KEY = "raise-expert-draft";
export const BUILDER_TEMP_FLOW_ID_KEY = "builder_temp_flow_id";

// A draft with no owner was written before drafts recorded one, so nobody
// can be shown it.
export function isDraftOwner(
  ownerId: unknown,
  userId: string | null | undefined,
): boolean {
  return typeof ownerId === "string" && ownerId !== "" && ownerId === userId;
}

// The storage keys go at once, before any page change the caller makes next;
// the builder's drafts follow once their database has loaded.
export async function clearAccountDrafts(
  outgoingOwnerId?: string,
): Promise<void> {
  if (typeof window === "undefined") return;
  try {
    // The builder's key also starts one for each organization.
    for (const key of Object.keys(window.sessionStorage)) {
      if (
        key === RAISE_DRAFT_STORAGE_KEY ||
        key === BUILDER_TEMP_FLOW_ID_KEY ||
        key.startsWith(`${BUILDER_TEMP_FLOW_ID_KEY}:`)
      )
        window.sessionStorage.removeItem(key);
    }
  } catch {
    // Storage the browser blocks holds nothing to clear.
  }
  const { db } = await import("@/lib/dexie/db");
  await db.drafts
    .filter((draft) => !draft.ownerId || draft.ownerId === outgoingOwnerId)
    .delete();
}
