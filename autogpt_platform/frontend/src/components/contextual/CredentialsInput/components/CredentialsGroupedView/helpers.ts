import {
  CredentialsProviderData,
  CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { getHostFromUrl } from "@/lib/utils/url";
import { filterSystemCredentials, getSystemCredentials } from "../../helpers";

export type CredentialField = [string, any];

type SavedCredential = {
  id: string;
  provider: string;
  type: string;
  title?: string | null;
  username?: string | null;
  owner_type?: string;
};

export function hasRequiredScopes(
  credential: { scopes?: string[]; type: string },
  requiredScopes?: string[],
) {
  if (credential.type !== "oauth2") return true;
  if (!requiredScopes || requiredScopes.length === 0) return true;
  const grantedScopes = new Set(credential.scopes || []);
  for (const scope of requiredScopes) {
    if (!grantedScopes.has(scope)) return false;
  }
  return true;
}

/** Check if a credential matches the discriminator values (e.g. MCP server URL). */
export function matchesDiscriminatorValues(
  credential: { host?: string | null; provider: string; type: string },
  discriminatorValues?: string[],
) {
  // MCP OAuth2 credentials must match by server URL
  if (credential.type === "oauth2" && credential.provider === "mcp") {
    if (!discriminatorValues || discriminatorValues.length === 0) return false;
    return (
      credential.host != null && discriminatorValues.includes(credential.host)
    );
  }
  // Host-scoped credentials match by host
  if (credential.type === "host_scoped" && credential.host) {
    if (!discriminatorValues || discriminatorValues.length === 0) return true;
    return discriminatorValues.some(
      (v) => getHostFromUrl(v) === credential.host,
    );
  }
  return true;
}

export function splitCredentialFieldsBySystem(
  credentialFields: CredentialField[],
  allProviders: CredentialsProvidersContextType | null,
) {
  if (!allProviders || credentialFields.length === 0) {
    return {
      userCredentialFields: [] as CredentialField[],
      systemCredentialFields: [] as CredentialField[],
    };
  }

  const userFields: CredentialField[] = [];
  const systemFields: CredentialField[] = [];

  for (const [key, schema] of credentialFields) {
    const providerNames = schema.credentials_provider || [];
    // A field whose steps refuse the platform's keys only takes the user's own
    const isSystemField =
      !schema.refuses_platform_credentials &&
      providerNames.some((providerName: string) => {
        const providerData = allProviders[providerName];
        return providerData?.isSystemProvider === true;
      });

    if (isSystemField) {
      systemFields.push([key, schema]);
    } else {
      userFields.push([key, schema]);
    }
  }

  return {
    userCredentialFields: userFields,
    systemCredentialFields: systemFields,
  };
}

export function areSystemCredentialProvidersLoading(
  systemCredentialFields: CredentialField[],
  allProviders: CredentialsProvidersContextType | null,
): boolean {
  if (!systemCredentialFields.length) return false;
  if (allProviders === null) return true;

  for (const [_, schema] of systemCredentialFields) {
    const providerNames = schema.credentials_provider || [];
    const hasAllProviders = providerNames.every(
      (providerName: string) => allProviders?.[providerName] !== undefined,
    );
    if (!hasAllProviders) return true;
  }

  return false;
}

export function hasMissingRequiredSystemCredentials(
  systemCredentialFields: CredentialField[],
  requiredCredentials: Set<string>,
  inputCredentials?: Record<string, unknown>,
  allProviders?: CredentialsProvidersContextType | null,
) {
  if (systemCredentialFields.length === 0) return false;
  if (allProviders === null) return false;

  return systemCredentialFields.some(([key, schema]) => {
    if (!requiredCredentials.has(key)) return false;
    if (inputCredentials?.[key]) return false;

    const providerNames = schema.credentials_provider || [];
    const credentialTypes = schema.credentials_types || [];
    const requiredScopes = schema.credentials_scopes;

    return !hasAvailableSystemCredential(
      providerNames,
      credentialTypes,
      requiredScopes,
      allProviders,
    );
  });
}

function hasAvailableSystemCredential(
  providerNames: string[],
  credentialTypes: string[],
  requiredScopes: string[] | undefined,
  allProviders: CredentialsProvidersContextType | null | undefined,
) {
  if (!allProviders) return false;

  for (const providerName of providerNames) {
    const providerData = allProviders[providerName];
    if (!providerData) continue;

    const systemCredentials = getSystemCredentials(
      providerData.savedCredentials ?? [],
    );

    for (const credential of systemCredentials) {
      const typeMatches =
        credentialTypes.length === 0 ||
        credentialTypes.includes(credential.type);
      const scopesMatch = hasRequiredScopes(credential, requiredScopes);

      if (!typeMatches) continue;
      if (!scopesMatch) continue;

      return true;
    }

    const allCredentials = providerData.savedCredentials ?? [];
    for (const credential of allCredentials) {
      const typeMatches =
        credentialTypes.length === 0 ||
        credentialTypes.includes(credential.type);
      const scopesMatch = hasRequiredScopes(credential, requiredScopes);

      if (!typeMatches) continue;
      if (!scopesMatch) continue;

      return true;
    }
  }

  return false;
}

/** The key a field starts on. The person's own and the platform's come first,
 *  for all of its services, and only then the team's and the organization's.
 *  Each time the first service with a key that fits decides: its platform key
 *  before another, and none where several fit. */
export function findSavedCredentialByProviderAndType(
  providerNames: string[],
  credentialTypes: string[],
  requiredScopes: string[] | undefined,
  allProviders: CredentialsProvidersContextType | null,
  discriminatorValues?: string[],
): SavedCredential | undefined {
  const fits = fitterFor(credentialTypes, requiredScopes, discriminatorValues);
  return findOnlyOne(providerNames, allProviders, (saved) => {
    const platform = getSystemCredentials(saved).filter(fits);
    return platform.length > 0 ? platform : saved.filter(fits);
  });
}

/** The same, without the platform's keys. */
export function findSavedUserCredentialByProviderAndType(
  providerNames: string[],
  credentialTypes: string[],
  requiredScopes: string[] | undefined,
  allProviders: CredentialsProvidersContextType | null,
  discriminatorValues?: string[],
): SavedCredential | undefined {
  const fits = fitterFor(credentialTypes, requiredScopes, discriminatorValues);
  return findOnlyOne(providerNames, allProviders, (saved) =>
    filterSystemCredentials(saved).filter(fits),
  );
}

type Saved = CredentialsProviderData["savedCredentials"];

function fitterFor(
  types: string[],
  scopes: string[] | undefined,
  discriminatorValues: string[] | undefined,
) {
  return (credential: Saved[number]) =>
    (types.length === 0 || types.includes(credential.type)) &&
    hasRequiredScopes(credential, scopes) &&
    matchesDiscriminatorValues(credential, discriminatorValues);
}

// None where the first service with any has several: that is the person's choice.
function findOnlyOne(
  providerNames: string[],
  allProviders: CredentialsProvidersContextType | null,
  choose: (saved: Saved) => Saved,
): SavedCredential | undefined {
  for (const isShared of [false, true]) {
    for (const name of providerNames) {
      const saved = (allProviders?.[name]?.savedCredentials ?? []).filter(
        ({ owner_type }) => Boolean(owner_type) === isShared,
      );
      const chosen = choose(saved);
      if (chosen.length === 1) return chosen[0];
      if (chosen.length > 1) return undefined;
    }
  }
  return undefined;
}
