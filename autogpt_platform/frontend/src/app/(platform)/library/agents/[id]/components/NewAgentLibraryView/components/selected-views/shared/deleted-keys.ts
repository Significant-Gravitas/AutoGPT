import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import { okData } from "@/app/api/helpers";
import { getCredentialDisplayName } from "@/components/contextual/CredentialsInput/helpers";
import type { RunPlace } from "@/components/contextual/CredentialsInput/run-place/helpers";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import { toDisplayName } from "@/providers/agent-credentials/helper";

// A provider's own key on the platform, such as "firecrawl-default": the
// server never gives a user's key an id like it
export const SDK_KEY_SUFFIX = "-default";

/** The keys a run ran with, or a schedule runs with, by field. */
export type StoredKeys = GraphExecution["credential_inputs"];
type StoredKey = NonNullable<StoredKeys>[string];

/** One of the user's saved keys, the platform's when `is_system` says so. */
export interface SavedKey {
  id: string;
  is_system?: boolean | null;
}

/** A credential field whose key was deleted. */
export interface DeletedKey {
  field: string;
  /** The deleted key's id: fields can share a key, and keys a name. */
  id: string;
  /** The key's saved title, else its provider's name. */
  name: string;
}

/**
 * The stored keys that are no longer among the user's saved ones. The
 * platform's keys are left to the server: a user can't delete them. None
 * count while the saved keys are loading, or for a provider not listed.
 */
export function getDeletedKeys(
  credentials: StoredKeys,
  allProviders: CredentialsProvidersContextType | null,
): DeletedKey[] {
  if (!allProviders) return [];
  const savedKeys = savedKeysOf(allProviders);
  return Object.entries(credentials ?? {}).flatMap(([field, credential]) => {
    if (!credential?.id || isPlatformKey(credential, savedKeys)) return [];
    if (!Object.hasOwn(allProviders, credential.provider)) return [];
    const saved = allProviders[credential.provider]?.savedCredentials;
    if (!saved || saved.some(({ id }) => id === credential.id)) return [];
    // It may be the team's, whose list couldn't be read.
    if (allProviders[credential.provider]?.hasUnreadShared) return [];
    return [toDeletedKey(field, credential)];
  });
}

/**
 * Of the keys the page took for deleted, the ones the user's keys as read
 * again don't list either. A key saved since, in another tab, is not deleted.
 */
export function checkDeletedKeys(
  missing: DeletedKey[],
  credentials: StoredKeys,
  savedKeys: SavedKey[],
) {
  const savedIDs = new Set(savedKeys.map(({ id }) => id));
  return missing.filter(({ field }) => {
    const id = credentials?.[field]?.id;
    return id === undefined || !savedIDs.has(id);
  });
}

/** The user's keys as the server has them now, and what their team and
 *  organization have where the workflow runs in one; none when a read fails. */
export async function readSavedKeys(
  request?: RequestInit,
  place?: RunPlace | null,
) {
  try {
    const [own, shared] = await Promise.all([
      getV1ListCredentials(request).then(okData),
      place ? place.readSharedAgain() : [],
    ]);
    return own && shared ? [...own, ...shared] : null;
  } catch {
    return null;
  }
}

/** The deleted keys' names, each once. */
export function getDeletedKeyNames(deletedKeys: DeletedKey[]) {
  return [...new Set(deletedKeys.map(({ name }) => name))];
}

/** How many keys were deleted, counted by id, not by name or field. */
export function countDeletedKeys(deletedKeys: DeletedKey[]) {
  return new Set(deletedKeys.map(({ id }) => id)).size;
}

/** Names as a list a sentence can hold: "A, B and C". */
export function formatNameList(names: string[]) {
  return new Intl.ListFormat("en", { type: "conjunction" }).format(names);
}

/** The user's saved keys, of every provider; none while they are loading. */
export function getSavedKeys(
  allProviders: CredentialsProvidersContextType | null,
): SavedKey[] | null {
  return allProviders ? savedKeysOf(allProviders) : null;
}

export function toDeletedKey(field: string, credential: StoredKey): DeletedKey {
  return {
    field,
    id: credential.id,
    name: getCredentialDisplayName(
      { title: credential.title },
      toDisplayName(credential.provider),
    ),
  };
}

// One of the platform's keys, which a user can't delete. A stored key
// doesn't say whose it is, so its id decides, never its title: users name
// their keys. The saved keys mark the platform's by id, and one they don't
// list may still be a provider's own SDK key.
export function isPlatformKey(credential: StoredKey, savedKeys: SavedKey[]) {
  if (credential.id.endsWith(SDK_KEY_SUFFIX)) return true;
  return savedKeys.some(
    (saved) => saved.id === credential.id && saved.is_system === true,
  );
}

function savedKeysOf(allProviders: CredentialsProvidersContextType) {
  return Object.values(allProviders).flatMap(
    (provider) => provider?.savedCredentials ?? [],
  );
}
