// The sign-in providers with an access step, apart from their components so
// the server can pick the same one when it reads the first render's data.
export const ACCESS_PROVIDER_IDS = ["microsoft", "google"] as const;

export type AccessProviderID = (typeof ACCESS_PROVIDER_IDS)[number];

export function isAccessProviderID(id: string): id is AccessProviderID {
  return (ACCESS_PROVIDER_IDS as readonly string[]).includes(id);
}

/** The first of the account's sign-in providers that has an access step. */
export function findAccessProvider(providers: readonly string[]) {
  return providers.find(isAccessProviderID) ?? null;
}
