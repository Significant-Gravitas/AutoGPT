import { CredentialsType } from "@/lib/autogpt-server-api/types";
import {
  DiscordIcon,
  GithubIcon,
  Globe02Icon,
  GoogleIcon,
  Key01Icon,
  LockIcon,
  LockPasswordIcon,
  MediumIcon,
  NotionIcon,
  TwitterIcon,
} from "@hugeicons/core-free-icons";
import { createIconComponent } from "@/components/atoms/Icon/Icon";
import { z } from "zod";

export const fallbackIcon = createIconComponent(Key01Icon);
const globeIcon = createIconComponent(Globe02Icon);
const lockIcon = createIconComponent(LockIcon);
const lockPasswordIcon = createIconComponent(LockPasswordIcon);
const githubIcon = createIconComponent(GithubIcon);
const googleIcon = createIconComponent(GoogleIcon);
const notionIcon = createIconComponent(NotionIcon);
const discordIcon = createIconComponent(DiscordIcon);
const mediumIcon = createIconComponent(MediumIcon);
const twitterIcon = createIconComponent(TwitterIcon);

export const providerIcons: Partial<
  Record<string, React.FC<{ className?: string }>>
> = {
  aiml_api: fallbackIcon,
  anthropic: fallbackIcon,
  apollo: fallbackIcon,
  database: fallbackIcon,
  e2b: fallbackIcon,
  github: githubIcon,
  google: googleIcon,
  groq: fallbackIcon,
  http: fallbackIcon,
  notion: notionIcon,
  nvidia: fallbackIcon,
  discord: discordIcon,
  d_id: fallbackIcon,
  elevenlabs: fallbackIcon,
  google_maps: googleIcon,
  jina: fallbackIcon,
  ideogram: fallbackIcon,
  linear: fallbackIcon,
  medium: mediumIcon,
  mem0: fallbackIcon,
  ollama: fallbackIcon,
  openai: fallbackIcon,
  openweathermap: fallbackIcon,
  open_router: fallbackIcon,
  llama_api: fallbackIcon,
  pinecone: fallbackIcon,
  enrichlayer: fallbackIcon,
  slant3d: fallbackIcon,
  screenshotone: fallbackIcon,
  smtp: fallbackIcon,
  replicate: fallbackIcon,
  reddit: fallbackIcon,
  fal: fallbackIcon,
  revid: fallbackIcon,
  twitter: twitterIcon,
  unreal_speech: fallbackIcon,
  exa: fallbackIcon,
  hubspot: fallbackIcon,
  smartlead: fallbackIcon,
  todoist: fallbackIcon,
  zerobounce: fallbackIcon,
};

export type OAuthPopupResultMessage = { message_type: "oauth_popup_result" } & (
  | {
      success: true;
      code: string;
      state: string;
    }
  | {
      success: false;
      message: string;
    }
);

export function countSupportedTypes(
  supportsOAuth2: boolean,
  supportsApiKey: boolean,
  supportsUserPassword: boolean,
  supportsHostScoped: boolean,
  supportsDeviceCode: boolean = false,
): number {
  return [
    supportsOAuth2,
    supportsApiKey,
    supportsUserPassword,
    supportsHostScoped,
    supportsDeviceCode,
  ].filter(Boolean).length;
}

export function getSupportedTypes(
  supportsOAuth2: boolean,
  supportsApiKey: boolean,
  supportsUserPassword: boolean,
  supportsHostScoped: boolean,
  supportsDeviceCode: boolean = false,
): CredentialsType[] {
  const types: CredentialsType[] = [];
  if (supportsOAuth2) types.push("oauth2");
  if (supportsDeviceCode) types.push("device_code");
  if (supportsApiKey) types.push("api_key");
  if (supportsUserPassword) types.push("user_password");
  if (supportsHostScoped) types.push("host_scoped");
  return types;
}

const CREDENTIAL_TYPE_LABELS: Record<CredentialsType, string> = {
  oauth2: "OAuth",
  api_key: "API Key",
  user_password: "Password",
  host_scoped: "Headers",
  device_code: "Device Auth",
};

export type ApiKeyWording = {
  /** Title case, for labels, tabs and buttons. */
  title: string;
  /** Mid-sentence form. */
  lower: string;
  /** Where the user creates one, when the provider has a page for it. */
  helpUrl?: string;
};

const DEFAULT_API_KEY_WORDING: ApiKeyWording = {
  title: "API Key",
  lower: "API key",
};

// Providers whose stored `api_key` credential is not called an API key by the
// provider itself. The stored type stays `api_key`; only the words change.
const API_KEY_WORDING: Partial<Record<string, ApiKeyWording>> = {
  github: {
    title: "Personal Access Token",
    lower: "personal access token",
    helpUrl: "https://github.com/settings/tokens",
  },
};

export function getApiKeyWording(provider?: string): ApiKeyWording {
  return (provider && API_KEY_WORDING[provider]) || DEFAULT_API_KEY_WORDING;
}

export function getCredentialTypeLabel(
  type: CredentialsType,
  provider?: string,
): string {
  if (type === "api_key") return getApiKeyWording(provider).title;
  return CREDENTIAL_TYPE_LABELS[type] ?? type;
}

type CredentialIcon = React.FC<{ className?: string; size?: string | number }>;

export function getCredentialTypeIcon(
  type: CredentialsType,
  provider?: string,
): CredentialIcon {
  if (type === "oauth2" && provider) {
    return providerIcons[provider] ?? globeIcon;
  }
  if (type === "device_code" && provider) {
    return providerIcons[provider] ?? globeIcon;
  }
  if (type === "user_password") return lockPasswordIcon;
  if (type === "host_scoped") return lockIcon;
  return fallbackIcon;
}

export function getActionButtonText(
  supportsOAuth2: boolean,
  supportsApiKey: boolean,
  supportsUserPassword: boolean,
  supportsHostScoped: boolean,
  hasExistingCredentials: boolean,
  provider?: string,
  supportsDeviceCode: boolean = false,
): string {
  const multipleTypes =
    countSupportedTypes(
      supportsOAuth2,
      supportsApiKey,
      supportsUserPassword,
      supportsHostScoped,
      supportsDeviceCode,
    ) > 1;

  if (multipleTypes) {
    return hasExistingCredentials ? "Add another credential" : "Add credential";
  }

  if (provider === "codex" && supportsOAuth2) {
    return hasExistingCredentials
      ? "Reconnect ChatGPT"
      : "Sign in with ChatGPT";
  }

  if (hasExistingCredentials) {
    if (supportsOAuth2) return "Connect another account";
    if (supportsDeviceCode) return "Connect another account";
    if (supportsApiKey) {
      return `Use a new ${getApiKeyWording(provider).lower}`;
    }
    if (supportsUserPassword) return "Add a new username and password";
    if (supportsHostScoped) return "Update headers";
    return "Add new credentials";
  } else {
    if (supportsOAuth2) return "Add account";
    if (supportsDeviceCode) return "Add account";
    if (supportsApiKey) return `Add ${getApiKeyWording(provider).lower}`;
    if (supportsUserPassword) return "Add username and password";
    if (supportsHostScoped) return "Add headers";
    return "Add credentials";
  }
}

export function getCredentialDisplayName(
  credential: {
    title?: string | null;
    username?: string;
    owner_type?: string;
  },
  displayName: string,
): string {
  const unnamed = credential.owner_type
    ? `${displayName} account`
    : `Your ${displayName} account`;
  return credential.title || credential.username || unnamed;
}

export function getRemovedCredentialMessage(
  removedCredentialTitle: string,
  selectedCredential:
    | { id: string; title?: string | null; username?: string }
    | undefined,
  providerName: string,
): string {
  if (!selectedCredential?.id) {
    return `${removedCredentialTitle} was removed. Choose a connection to keep this workflow running.`;
  }

  const replacement = getCredentialDisplayName(
    selectedCredential,
    providerName,
  );
  return `${removedCredentialTitle} was removed — now using ${replacement}.`;
}

export function getRefusedPlatformKeyMessage(
  selectedCredential:
    | { id: string; title?: string | null; username?: string }
    | undefined,
  providerName: string,
  hasOwnCredentials: boolean,
): string {
  const reason = `This step keeps what it creates in your ${providerName} account, so it can't use the platform's ${providerName} key.`;
  if (selectedCredential?.id) {
    return `${reason} Now using ${getCredentialDisplayName(selectedCredential, providerName)}.`;
  }
  return hasOwnCredentials
    ? `${reason} Choose one of your own ${providerName} keys.`
    : `${reason} Add your own ${providerName} key.`;
}

export function getMissingScopes(
  requiredScopes: string[],
  grantedScopes: string[] | null | undefined,
): string[] {
  const granted = new Set(grantedScopes ?? []);
  return requiredScopes.filter((scope) => !granted.has(scope));
}

export function getScopeShortfallMessage(missingScopes: string[]): string {
  const plural = missingScopes.length > 1;
  return (
    `The account connected, but the ${plural ? "permissions" : "permission"} ` +
    `${missingScopes.join(", ")} ${plural ? "were" : "was"} not granted. ` +
    `Reconnect and approve ${plural ? "them" : "it"} to use this account here.`
  );
}

export const OAUTH_TIMEOUT_MS = 5 * 60 * 1000;
export const MASKED_KEY_LENGTH = 15;

export function isSystemCredential(credential: {
  title?: string | null;
  is_system?: boolean;
}): boolean {
  // The backend sets the flag from the key's id; the title is only a guess
  if (typeof credential.is_system === "boolean") return credential.is_system;
  if (!credential.title) return false;
  const titleLower = credential.title.toLowerCase();
  return (
    titleLower.includes("system") ||
    titleLower.startsWith("use credits for") ||
    titleLower.includes("use credits")
  );
}

/** What a field may start on by itself, of the ones that fit it: the team's or
 *  the organization's only where there is nothing else. */
export function ownBeforeShared<T extends { owner_type?: string }>(
  credentials: T[],
): T[] {
  const own = credentials.filter((credential) => !credential.owner_type);
  return own.length > 0 ? own : credentials;
}

export function filterSystemCredentials<
  T extends { title?: string | null; is_system?: boolean },
>(credentials: T[]): T[] {
  return credentials.filter((cred) => !isSystemCredential(cred));
}

export function getSystemCredentials<
  T extends { title?: string | null; is_system?: boolean },
>(credentials: T[]): T[] {
  return credentials.filter((cred) => isSystemCredential(cred));
}

export type DeleteResult =
  | { deleted: true; webhooks_left?: boolean }
  | { deleted: false; need_confirmation: true; message: string };

export type DeleteState = {
  warningMessage: string | null;
  credentialToDelete: { id: string; title: string } | null;
  shouldUnselectCurrent: boolean;
  webhooksLeft?: boolean;
};

export async function processCredentialDeletion(
  credentialToDelete: { id: string; title: string },
  selectedCredentialId: string | undefined,
  deleteCredentials: (id: string, force: boolean) => Promise<DeleteResult>,
  force: boolean,
): Promise<DeleteState> {
  const result = await deleteCredentials(credentialToDelete.id, force);

  if (result.deleted) {
    return {
      warningMessage: null,
      credentialToDelete: null,
      shouldUnselectCurrent: selectedCredentialId === credentialToDelete.id,
      webhooksLeft: result.webhooks_left,
    };
  }

  if ("need_confirmation" in result && result.need_confirmation) {
    return {
      warningMessage:
        result.message || "This credential is in use. Force delete?",
      credentialToDelete,
      shouldUnselectCurrent: false,
    };
  }

  return {
    warningMessage: null,
    credentialToDelete,
    shouldUnselectCurrent: false,
  };
}

export function findExistingHostCredentials<
  T extends { type: string; id: string; host?: string },
>(credentials: T[], host: string): T[] {
  return credentials.filter(
    (c) => c.type === "host_scoped" && "host" in c && c.host === host,
  );
}

export function hasExistingHostCredential<
  T extends { type: string; host?: string },
>(credentials: T[], host: string): boolean {
  return credentials.some(
    (c) => c.type === "host_scoped" && "host" in c && c.host === host,
  );
}

// Mirrors SCOPE_RULES in backend/data/credential_scope.py: these providers'
// blocks connect to a server the workflow names, so a login's scope says which
// one, as <scheme>://host[:port].
const SERVER_SCOPE_SCHEMES: Record<string, { value: string; label: string }[]> =
  {
    smtp: [{ value: "smtp", label: "SMTP" }],
    database: [
      { value: "postgresql", label: "PostgreSQL" },
      { value: "mysql", label: "MySQL" },
      { value: "mssql", label: "Microsoft SQL Server" },
    ],
  };

export function getServerScopeSchemes(provider: string) {
  return SERVER_SCOPE_SCHEMES[provider] ?? null;
}

// The examples in the server messages, as in SCOPE_RULES.
const SERVER_EXAMPLES: Record<string, { host: string; port: number }> = {
  smtp: { host: "smtp.example.com", port: 587 },
  database: { host: "db.example.com", port: 5432 },
};

const SERVER_PATTERN =
  /^(\[[0-9a-fA-F:.]+\]|[A-Za-z0-9._-]+)(?::([0-9]{1,5}))?$/;

export function isValidServer(server: string) {
  const match = SERVER_PATTERN.exec(server.trim());
  if (!match) return false;
  if (match[2] === undefined) return true;
  const port = Number(match[2]);
  return port >= 1 && port <= 65535;
}

export function getInvalidServerMessage(provider: string) {
  const { host, port } = SERVER_EXAMPLES[provider] ?? SERVER_EXAMPLES.smtp;
  return `Enter a valid server, like ${host} or ${host}:${port} (port 1-65535)`;
}

export function getServerFieldSchema(provider: string) {
  return z
    .string()
    .trim()
    .min(1, "Server is required")
    .refine(isValidServer, getInvalidServerMessage(provider));
}

export function buildServerScope(scheme: string, server: string) {
  return `${scheme}://${server.trim().toLowerCase()}`;
}

export type ActionTarget =
  | "type_selector"
  | "oauth"
  | "device_code"
  | "api_key"
  | "user_password"
  | "host_scoped"
  | null;

export function resolveActionTarget(
  hasMultipleCredentialTypes: boolean,
  supportsOAuth2: boolean,
  supportsApiKey: boolean,
  supportsUserPassword: boolean,
  supportsHostScoped: boolean,
  supportsDeviceCode: boolean = false,
): ActionTarget {
  if (hasMultipleCredentialTypes) return "type_selector";
  if (supportsOAuth2) return "oauth";
  if (supportsDeviceCode) return "device_code";
  if (supportsApiKey) return "api_key";
  if (supportsUserPassword) return "user_password";
  if (supportsHostScoped) return "host_scoped";
  return null;
}

export type HeaderPair = { key: string; value: string };

// Trims everything the backend's str.strip() trims. trim() keeps U+001C to
// U+001F and U+0085, so a header of only those would pass here and then be
// refused by the backend.
const STRIPPED_BY_BACKEND = /[\s\u001c-\u001f\u0085]/;

function trimLikeBackend(text: string) {
  let start = 0;
  let end = text.length;
  while (start < end && STRIPPED_BY_BACKEND.test(text[start])) start++;
  while (end > start && STRIPPED_BY_BACKEND.test(text[end - 1])) end--;
  return text.slice(start, end);
}

export function headerPairsToRecord(
  pairs: HeaderPair[],
): Record<string, string> {
  return pairs.reduce(
    (acc, pair) => {
      if (trimLikeBackend(pair.key) && trimLikeBackend(pair.value)) {
        acc[trimLikeBackend(pair.key)] = trimLikeBackend(pair.value);
      }
      return acc;
    },
    {} as Record<string, string>,
  );
}

export function hasRepeatedHeaderName(pairs: HeaderPair[]) {
  const names = pairs
    .filter((pair) => trimLikeBackend(pair.key) && trimLikeBackend(pair.value))
    .map((pair) => trimLikeBackend(pair.key).toLowerCase());
  return new Set(names).size !== names.length;
}

export function addHeaderPairToList(pairs: HeaderPair[]): HeaderPair[] {
  return [...pairs, { key: "", value: "" }];
}

export function removeHeaderPairFromList(
  pairs: HeaderPair[],
  index: number,
): HeaderPair[] {
  if (pairs.length <= 1) return pairs;
  return pairs.filter((_, i) => i !== index);
}

export function updateHeaderPairInList(
  pairs: HeaderPair[],
  index: number,
  field: "key" | "value",
  value: string,
): HeaderPair[] {
  const newPairs = [...pairs];
  newPairs[index] = { ...newPairs[index], [field]: value };
  return newPairs;
}
