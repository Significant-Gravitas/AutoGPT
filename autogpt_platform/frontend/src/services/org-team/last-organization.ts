import { Key, storage } from "@/services/storage/local-storage";
import type { Org } from "./store";

export interface LastOrganization {
  id: string;
  /** Null in a browser from before the name was kept. */
  name: string | null;
}

/**
 * Keeps the company's organization that is open, with its name: once the
 * person is no longer in it, nothing else could say which one it was. Their
 * own personal one isn't kept, nor anything for somebody who has no other.
 */
export function keepLastOrganization(org: Org | undefined) {
  if (!org || org.isPersonal) return forgetLastOrganization();
  write({ id: org.id, name: org.name });
}

/**
 * Keeps one the server couldn't say anything about, for the next page load,
 * unless another company's organization has been opened since.
 */
export function keepForNextLoad(last: LastOrganization) {
  if (!storage.get(Key.LAST_ORGANIZATION)) write(last);
}

export function readLastOrganization(): LastOrganization | null {
  return parse(storage.get(Key.LAST_ORGANIZATION)) ?? readSaved();
}

export function forgetLastOrganization() {
  storage.clean(Key.LAST_ORGANIZATION);
}

function write(last: LastOrganization) {
  storage.set(Key.LAST_ORGANIZATION, JSON.stringify(last));
}

function parse(kept: string | null | undefined): LastOrganization | null {
  if (!kept) return null;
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
