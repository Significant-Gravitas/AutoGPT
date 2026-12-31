import { ImpersonationState } from "@/lib/impersonation";
import { Key, storage } from "@/services/storage/local-storage";
import type { Org } from "./store";

export interface LastOrganization {
  id: string;
  /** Null in a browser from before the name was kept. */
  name: string | null;
}

// Kept in place of an admin's own while they act as somebody else, so that
// what that person had open isn't taken for theirs afterwards.
const NOT_THEIR_OWN = "acting-as-somebody-else";

/**
 * Keeps the company's organization that is open, with its name: once the
 * person is no longer in it, nothing else could say which one it was. Their
 * own personal one isn't kept, nor anything for somebody who has no other.
 */
export function keepLastOrganization(org: Org | undefined) {
  if (ImpersonationState.get()) {
    if (!storage.get(Key.LAST_ORGANIZATION)) {
      storage.set(Key.LAST_ORGANIZATION, NOT_THEIR_OWN);
    }
    return;
  }
  if (!org || org.isPersonal) return clearLastOrganization();
  write({ id: org.id, name: org.name });
}

/**
 * Keeps one the server couldn't say anything about, unless another company's
 * organization has been opened since.
 */
export function keepUntilAnswered(last: LastOrganization) {
  if (!storage.get(Key.LAST_ORGANIZATION)) write(last);
}

export function readLastOrganization(): LastOrganization | null {
  const kept = storage.get(Key.LAST_ORGANIZATION);
  return kept ? parse(kept) : readSaved();
}

/** Forgets it, if it is still the one that is kept. */
export function forgetLastOrganization(orgID: string) {
  if (ImpersonationState.get()) return;
  const kept = storage.get(Key.LAST_ORGANIZATION);
  if (kept && parse(kept)?.id === orgID) clearLastOrganization();
}

/** For whoever signs in next in this browser. */
export function clearLastOrganization() {
  storage.clean(Key.LAST_ORGANIZATION);
}

function write(last: LastOrganization) {
  storage.set(Key.LAST_ORGANIZATION, JSON.stringify(last));
}

function parse(kept: string): LastOrganization | null {
  try {
    const { id, name } = JSON.parse(kept) as Partial<LastOrganization>;
    if (typeof id !== "string") return null;
    return { id, name: typeof name === "string" ? name : null };
  } catch {
    return null;
  }
}

function readSaved(): LastOrganization | null {
  const id = storage.get(Key.ACTIVE_ORG);
  return id ? { id, name: null } : null;
}
