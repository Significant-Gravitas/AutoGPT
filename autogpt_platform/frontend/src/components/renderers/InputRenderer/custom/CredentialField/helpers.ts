import { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api";
import { getHostFromUrl } from "@/lib/utils/url";
import {
  DiscordIcon,
  GithubIcon,
  GoogleIcon,
  LockKeyIcon,
  MediumIcon,
  Notion01Icon,
  TwitterIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

export const filterCredentialsByProvider = (
  credentials: CredentialsMetaResponse[] | undefined,
  provider: string,
  schema?: BlockIOCredentialsSubSchema,
  discriminatorValue?: string,
) => {
  const filtered =
    credentials?.filter((credential) => {
      // First filter by provider
      if (provider !== credential.provider) {
        return false;
      }

      // Check if credential type is supported by this block
      if (schema && !schema.credentials_types.includes(credential.type)) {
        return false;
      }

      // Filter OAuth credentials that have sufficient scopes for this block
      if (credential.type === "oauth2" && schema?.credentials_scopes) {
        const credentialScopes = new Set(credential.scopes || []);
        const requiredScopes = new Set(schema.credentials_scopes);
        const hasAllScopes = [...requiredScopes].every((scope) =>
          credentialScopes.has(scope),
        );
        if (!hasAllScopes) {
          return false;
        }
      }

      // Filter host_scoped credentials by host matching
      if (credential.type === "host_scoped") {
        if (!discriminatorValue) {
          return false;
        }
        const hostFromUrl = getHostFromUrl(discriminatorValue);
        return hostFromUrl === credential.host;
      }

      return true;
    }) ?? [];
  return {
    credentials: filtered,
    exists: filtered.length > 0,
  };
};

export function toDisplayName(provider: string): string {
  // Special cases that need manual handling
  const specialCases: Record<string, string> = {
    aiml_api: "AI/ML API",
    d_id: "D-ID",
    e2b: "E2B",
    heygen: "HeyGen",
    llama_api: "Llama API",
    xai: "xAI",
    codex: "OpenAI",
    open_router: "Open Router",
    smtp: "SMTP",
    revid: "Rev.ID",
    sam_gov: "SAM.gov",
    sandbox_co_in: "Sandbox.co.in",
    callrail: "CallRail",
    shipstation: "ShipStation",
  };

  if (specialCases[provider]) {
    return specialCases[provider];
  }

  // General case: convert snake_case to Title Case
  return provider
    .split(/[_-]/)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

export function isCredentialFieldSchema(schema: unknown): boolean {
  return (
    typeof schema === "object" &&
    schema !== null &&
    "credentials_provider" in schema
  );
}

export const providerIcons: Partial<Record<string, IconSvgElement>> = {
  aiml_api: LockKeyIcon,
  anthropic: LockKeyIcon,
  apollo: LockKeyIcon,
  e2b: LockKeyIcon,
  github: GithubIcon,
  google: GoogleIcon,
  groq: LockKeyIcon,
  http: LockKeyIcon,
  notion: Notion01Icon,
  nvidia: LockKeyIcon,
  discord: DiscordIcon,
  d_id: LockKeyIcon,
  google_maps: GoogleIcon,
  jina: LockKeyIcon,
  ideogram: LockKeyIcon,
  linear: LockKeyIcon,
  medium: MediumIcon,
  mem0: LockKeyIcon,
  ollama: LockKeyIcon,
  openai: LockKeyIcon,
  openweathermap: LockKeyIcon,
  open_router: LockKeyIcon,
  llama_api: LockKeyIcon,
  pinecone: LockKeyIcon,
  enrichlayer: LockKeyIcon,
  slant3d: LockKeyIcon,
  screenshotone: LockKeyIcon,
  smtp: LockKeyIcon,
  replicate: LockKeyIcon,
  reddit: LockKeyIcon,
  fal: LockKeyIcon,
  revid: LockKeyIcon,
  twitter: TwitterIcon,
  unreal_speech: LockKeyIcon,
  exa: LockKeyIcon,
  hubspot: LockKeyIcon,
  smartlead: LockKeyIcon,
  todoist: LockKeyIcon,
  zerobounce: LockKeyIcon,
};

export const getDiscriminatorValue = (
  formData: Record<string, unknown>,
  schema: BlockIOCredentialsSubSchema,
): string | undefined => {
  const discriminator = schema.discriminator;
  const discriminatorValues = schema.discriminator_values;

  const value = [
    discriminator ? formData[discriminator] : null,
    ...(discriminatorValues || []),
  ].find(Boolean);

  return value === undefined || value === null ? undefined : String(value);
};

export const getCredentialProviderFromSchema = (
  formData: Record<string, unknown>,
  schema: BlockIOCredentialsSubSchema,
  selectedProvider?: string,
) => {
  const discriminator = schema.discriminator;
  const discriminatorMapping = schema.discriminator_mapping;
  const providers = schema.credentials_provider;

  const discriminatorValue = getDiscriminatorValue(formData, schema);

  const discriminatedProvider = discriminatorMapping
    ? discriminatorMapping[discriminatorValue ?? ""]
    : null;

  const legacySelectedProvider = providers.find(
    (provider) =>
      discriminator &&
      discriminatorMapping &&
      discriminatorValue === undefined &&
      provider === selectedProvider,
  );
  if (legacySelectedProvider) return legacySelectedProvider;

  if (providers.length > 1) {
    if (!discriminator) {
      throw new Error(
        "Multi-provider credential input requires discriminator!",
      );
    }
    if (!discriminatedProvider) {
      return null;
    }
    return discriminatedProvider;
  }

  if (discriminator && discriminatorMapping) {
    return discriminatedProvider ?? null;
  }

  return providers[0];
};

export const credentialNotApplicable = (
  formData: Record<string, unknown>,
  schema: BlockIOCredentialsSubSchema,
  selectedProvider?: string,
): boolean => {
  const mapping = schema.discriminator_mapping;
  if (!schema.discriminator || !mapping) return false;

  const value = getDiscriminatorValue(formData, schema);
  if (value === undefined || value === null) return !selectedProvider;

  return (
    schema.credential_free_discriminator_values?.some(
      (freeValue) => String(freeValue) === value,
    ) ?? false
  );
};

export function credentialRequiredForSelection(
  formData: Record<string, unknown>,
  schema: BlockIOCredentialsSubSchema,
): boolean {
  return (
    schema.credential_free_discriminator_values !== undefined &&
    getDiscriminatorValue(formData, schema) !== undefined &&
    !credentialNotApplicable(formData, schema)
  );
}
