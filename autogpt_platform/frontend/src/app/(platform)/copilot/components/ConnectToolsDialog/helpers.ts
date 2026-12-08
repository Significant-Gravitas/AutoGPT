import type { getOnboardingDetectedToolsResponse } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { DetectedToolsResponse } from "@/app/api/__generated__/models/detectedToolsResponse";
import {
  AuthType,
  type ConnectableProvider,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";

export const POLL_INTERVAL_MS = 2_500;
// ~20 seconds of polling for inbox discovery right after AccessStep connects
// Gmail or Outlook.
const MAX_DETECTED_TOOLS_POLLS = 8;
// Connecting a mailbox here starts a scan in the background; this is long
// enough for it to land, and bounds the wait for one that never does.
const MAILBOX_SCAN_WAIT_MS = 30_000;

type Mailbox = "google" | "microsoft";

/** A mailbox connected from the panel, whose scan is still awaited. */
export interface MailboxScan {
  mailbox: Mailbox;
  startedAt: number;
}

export function mailboxOf(providerId: string): Mailbox | null {
  return providerId === "google" || providerId === "microsoft"
    ? providerId
    : null;
}

function hasScanned(detected: DetectedToolsResponse | null, mailbox: Mailbox) {
  return (
    Boolean(detected?.ready) &&
    (detected?.mail_provider === mailbox || detected?.mail_provider === "both")
  );
}

// Polls while inbox discovery has not answered, and again after a mailbox
// is connected here until the result names it, each for a bounded time.
export function detectedToolsPollInterval(
  state: {
    data?: getOnboardingDetectedToolsResponse;
    dataUpdateCount: number;
    errorUpdateCount: number;
  },
  scan: MailboxScan | null,
  now: number,
): number | false {
  const response = state.data;
  const detected = response?.status === 200 ? response.data : null;
  if (
    scan &&
    !hasScanned(detected, scan.mailbox) &&
    now - scan.startedAt < MAILBOX_SCAN_WAIT_MS
  ) {
    return POLL_INTERVAL_MS;
  }
  if (response && (response.status !== 200 || response.data.ready)) {
    return false;
  }
  // A failed request never reaches `data`, so the budget counts errors too.
  const attempts = state.dataUpdateCount + state.errorUpdateCount;
  return attempts > MAX_DETECTED_TOOLS_POLLS ? false : POLL_INTERVAL_MS;
}

// Null until discovery has answered, so its first answer is not a change.
export function detectedToolsKey(
  detected: DetectedToolsResponse | null | undefined,
) {
  return detected === undefined ? null : JSON.stringify(detected);
}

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
