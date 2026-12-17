import { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import { getHostFromUrl } from "@/lib/utils/url";
import { filterSystemCredentials, getSystemCredentials } from "../../helpers";

export type CredentialField = [string, any];

export function getProviderLabels(fields: CredentialField[]) {
  const choices = fields.filter(
    ([, schema]) => schema.credentials_provider?.length > 1,
  );
  const labels = new Map<string, string>();
  if (choices.length > 1) {
    choices.forEach(([key, schema], index) => {
      const title = schema.display_name || schema.title;
      const label = `Provider ${index + 1} of ${choices.length}`;
      labels.set(key, title ? `${label} (${title})` : label);
    });
  }
  return labels;
}

type SavedCredential = {
  id: string;
  provider: string;
  type: string;
  title?: string | null;
  username?: string | null;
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

export function findSavedCredentialByProviderAndType(
  providerNames: string[],
  credentialTypes: string[],
  requiredScopes: string[] | undefined,
  allProviders: CredentialsProvidersContextType | null,
  discriminatorValues?: string[],
): SavedCredential | undefined {
  for (const providerName of providerNames) {
    const providerData = allProviders?.[providerName];
    if (!providerData) continue;

    const systemCredentials = getSystemCredentials(
      providerData.savedCredentials ?? [],
    );

    const matchingCredentials: SavedCredential[] = [];

    for (const credential of systemCredentials) {
      const typeMatches =
        credentialTypes.length === 0 ||
        credentialTypes.includes(credential.type);
      const scopesMatch = hasRequiredScopes(credential, requiredScopes);
      const hostMatches = matchesDiscriminatorValues(
        credential,
        discriminatorValues,
      );

      if (!typeMatches) continue;
      if (!scopesMatch) continue;
      if (!hostMatches) continue;

      matchingCredentials.push(credential as SavedCredential);
    }

    if (matchingCredentials.length === 0) {
      const allCredentials = providerData.savedCredentials ?? [];
      for (const credential of allCredentials) {
        const typeMatches =
          credentialTypes.length === 0 ||
          credentialTypes.includes(credential.type);
        const scopesMatch = hasRequiredScopes(credential, requiredScopes);
        const hostMatches = matchesDiscriminatorValues(
          credential,
          discriminatorValues,
        );

        if (!typeMatches) continue;
        if (!scopesMatch) continue;
        if (!hostMatches) continue;

        matchingCredentials.push(credential as SavedCredential);
      }
    }

    if (matchingCredentials.length === 1) {
      return matchingCredentials[0];
    }
    if (matchingCredentials.length > 1) {
      return undefined;
    }
  }

  return undefined;
}

export function findSavedUserCredentialByProviderAndType(
  providerNames: string[],
  credentialTypes: string[],
  requiredScopes: string[] | undefined,
  allProviders: CredentialsProvidersContextType | null,
  discriminatorValues?: string[],
): SavedCredential | undefined {
  for (const providerName of providerNames) {
    const providerData = allProviders?.[providerName];
    if (!providerData) continue;

    const userCredentials = filterSystemCredentials(
      providerData.savedCredentials ?? [],
    );

    const matchingCredentials: SavedCredential[] = [];

    for (const credential of userCredentials) {
      const typeMatches =
        credentialTypes.length === 0 ||
        credentialTypes.includes(credential.type);
      const scopesMatch = hasRequiredScopes(credential, requiredScopes);
      const hostMatches = matchesDiscriminatorValues(
        credential,
        discriminatorValues,
      );

      if (!typeMatches) continue;
      if (!scopesMatch) continue;
      if (!hostMatches) continue;

      matchingCredentials.push(credential as SavedCredential);
    }

    if (matchingCredentials.length === 1) {
      return matchingCredentials[0];
    }
    if (matchingCredentials.length > 1) {
      return undefined;
    }
  }

  return undefined;
}
