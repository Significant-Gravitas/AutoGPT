import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  AuthType,
  type ConnectableProvider,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";

// What the section shows when the model picked nothing — a thin
// transcript, a skipped dump, or a job that never landed. An empty
// "Connect your tools" panel reads as a broken dialog, and these are what
// most people wire up first anyway.
const FALLBACK_PROVIDER_IDS = [
  "google",
  "slack",
  "notion",
  "github",
  "discord",
  "todoist",
];
const FALLBACK_COUNT = 6;

// An id the model named twice keeps its first reason, so the section never
// renders two cards under the same React key.
export function firstMentionOfEachProvider<T extends { provider: string }>(
  recommendations: T[],
) {
  const named = new Set<string>();
  return recommendations.filter((recommendation) => {
    if (named.has(recommendation.provider)) return false;
    named.add(recommendation.provider);
    return true;
  });
}

// Match a recommendation id against either a native provider id, a merged
// hosted MCP catalog entry name (e.g. `mcp_notion` merged onto `notion`), or
// its service key.
export function findConnectableProvider(
  all: ConnectableProvider[],
  id: string,
): ConnectableProvider | undefined {
  return (
    all.find((provider) => provider.id === id) ??
    all.find((provider) => provider.searchTerms?.includes(id)) ??
    all.find((provider) => provider.serviceId === id)
  );
}

// Prefer the 1-click hosted MCP sign-in when a provider has no native methods,
// or when its native methods lack OAuth2 while its hosted MCP server supports
// OAuth.
export function shouldPreferMcp(provider: ConnectableProvider): boolean {
  if (!provider.mcpServer) return false;
  if (provider.supportedAuthTypes.length === 0) return true;
  return (
    !provider.supportedAuthTypes.includes(AuthType.oauth2) &&
    provider.mcpServer.auth_methods.includes("oauth")
  );
}

export function isProviderConnected(
  provider: ConnectableProvider,
  credentials: CredentialsMetaResponse[],
): boolean {
  const aliases = provider.searchTerms ?? [];
  return credentials.some(
    (credential) =>
      credential.provider === provider.id ||
      credential.mcp_catalog_entry === provider.id ||
      aliases.includes(credential.provider) ||
      (Boolean(credential.mcp_catalog_entry) &&
        aliases.includes(credential.mcp_catalog_entry!)) ||
      (Boolean(credential.service) &&
        credential.service === provider.serviceId),
  );
}

export function mailProviderLabel(
  mailProvider: string | null | undefined,
): string {
  if (mailProvider === "google") return "Gmail";
  if (mailProvider === "microsoft") return "Outlook";
  return "inbox";
}

// The preferred ids in order, padded from the rest of the registry so a
// deployment missing some of them still fills the section.
export function fallbackProviders(all: ConnectableProvider[]) {
  const byPreference = FALLBACK_PROVIDER_IDS.map((id) =>
    all.find((provider) => provider.id === id),
  ).filter((provider) => provider !== undefined);
  const picked = new Set(byPreference.map((provider) => provider.id));
  const padding = all.filter((provider) => !picked.has(provider.id));
  return [...byPreference, ...padding].slice(0, FALLBACK_COUNT);
}
