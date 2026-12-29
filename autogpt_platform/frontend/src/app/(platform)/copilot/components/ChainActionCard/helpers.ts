import type { ProviderMetadata } from "@/app/api/__generated__/models/providerMetadata";
import {
  credentialHosts,
  credentialService,
} from "@/components/contextual/CredentialsInput/service-identity";
import type { CredentialField } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/helpers";
import { formatProviderName } from "@/components/contextual/IntegrationsPanel/helpers";
import type { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import type { RJSFSchema } from "@rjsf/utils";
import type { ExpertGrant } from "../SetupRequirementsCard/helpers";
import type {
  ClarifyingQuestion,
  QuestionAnswer,
} from "../../helpers/clarifying-questions";

/** One question card's ask. The card owns the inputs; the asking component
 *  keeps the answers so it can still build its own message. */
export interface QuestionRequest {
  id: string;
  questions: ClarifyingQuestion[];
  answers: Record<string, QuestionAnswer>;
  onAnswer: (keyword: string, value: QuestionAnswer) => void;
  onSkip: () => void;
}

/** One setup card's editable run inputs, lifted out of the chain rows into
 *  its own card below the chain — one card per block/agent, titled by it. */
export interface InputsRequest {
  id: string;
  title?: string;
  schema: RJSFSchema | null;
  values: Record<string, unknown>;
  onChange: (values: Record<string, unknown>) => void;
  hasAdvanced: boolean;
  showAdvanced: boolean;
  onToggleAdvanced: () => void;
}

/** "SendDiscordMessageBlock" → "Send Discord Message". Agent names with
 *  regular spacing pass through unchanged. */
export function formatInputsTitle(name: string): string {
  const spaced = name
    .replace(/Block$/, "")
    .replace(/_/g, " ")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .trim();
  return spaced || name;
}

/** One MCP server's ask. Unlike ConnectorRequest, MCP servers aren't
 *  platform providers — the hidden MCPSetupCard keeps the OAuth/token state
 *  machine and hands the table row its state + callbacks. */
export interface McpConnectorRequest {
  id: string;
  service: string;
  serverUrl: string;
  /** The catalog's logo for the server, when it is catalogued. */
  iconId: string | null;
  /** The server takes only a token: no sign-in page to open. */
  tokenOnly: boolean;
  /** The catalog's note on which token to create, for token-only servers. */
  setupInstructions: string | null;
  connected: boolean;
  loading: boolean;
  error: string | null;
  showManualToken: boolean;
  authScheme: "basic" | "bearer";
  grantable: boolean;
  granting: boolean;
  onConnect: () => void;
  onUseToken: (token: string) => void;
  onGrant: () => void;
}

/** One setup card's ask, handed to the chain so every card in the chain can
 *  be answered from a single connectors table. */
export interface ConnectorRequest {
  id: string;
  fields: CredentialField[];
  selected: Record<string, CredentialsMetaInput | undefined>;
  onChange: (key: string, value?: CredentialsMetaInput) => void;
  /** The user picked or signed in to an account for the field `key` on this
   *  row. Distinct from a credential merely being present, which is also true
   *  of a card re-rendered from chat history. Carries the credential the
   *  sign-in reported, if it did. */
  onConnected: (key: string, credentialId?: string) => void;
  /** A saved credential the provider refused when the tool ran. It stays on
   *  file, so without this the row would auto-select it and read Connected
   *  with nothing to click. */
  rejectedCredentialId?: string;
}

export interface ConnectorRow {
  key?: string;
  iconId?: string;
  provider: string;
  displayName: string;
  description: string | null;
  schema: CredentialField[1];
  selected?: CredentialsMetaInput;
  select: (value?: CredentialsMetaInput) => void;
  onConnected: (credentialId?: string) => void;
  /** Set when an expert asked: an account credential only counts once the
   *  expert has been granted it, so the connect dialog offers the account's
   *  existing credentials first and a freshly connected one is granted. */
  expertGrant?: ExpertGrant;
  /** A merged request whose own field does not hold `selected`. The row
   *  reports the FIRST target's value, so without this a second card asking
   *  for the same provider reads as answered while its field is still empty. */
  hasUnansweredTarget: boolean;
  /** Selections on a merged row can lose access independently when scopes widen. */
  selectedTargets?: {
    requestId: string;
    field: string;
    credentialId: string;
    clear: () => void;
  }[];
  /** Copy a shared selection to unanswered fields without reporting a sign-in. */
  fillMissing?: () => void;
  /** Saved credentials a merged card reported refused. None is usable until
   *  the user signs in to it again from this row. */
  rejectedCredentialIds: string[];
}

/** Group requests by provider, host and credential types. Two compatible
 *  GitHub requests share one "Connect GitHub" row that answers both.
 *  Skip fields whose provider cannot be resolved. */
export function toConnectorRows(
  requests: ConnectorRequest[],
  providers: ProviderMetadata[],
): ConnectorRow[] {
  const byName = new Map(providers.map((p) => [p.name, p]));
  const rows = new Map<
    string,
    {
      schema: CredentialField[1];
      selected?: CredentialsMetaInput;
      targets: { request: ConnectorRequest; key: string }[];
      expertGrant?: ExpertGrant;
    }
  >();

  for (const request of requests) {
    for (const [key, schema] of request.fields) {
      const provider = schema.credentials_provider?.[0];
      if (!provider) continue;
      const hosts = credentialHosts(schema);
      // A Discord bot token and a Discord OAuth account cannot answer
      // each other's cards. Only merge identical sets of accepted types.
      const types = [...new Set<string>(schema.credentials_types ?? [])].sort();
      // MCP OAuth matches the full server URL, including the path. Unlike
      // host-scoped credentials, two servers can share the same host.
      const servers =
        provider === "mcp" && (!types.length || types.includes("oauth2"))
          ? [...new Set<string>(schema.discriminator_values ?? [])].sort()
          : undefined;
      const rowKey = JSON.stringify([provider, hosts, types, servers]);
      const row = rows.get(rowKey);
      if (!row) {
        rows.set(rowKey, {
          schema,
          targets: [{ request, key }],
          selected: request.selected[key],
          expertGrant: schema.expert_grant as ExpertGrant | undefined,
        });
        continue;
      }
      // A granted credential answers every merged requirement at once, so
      // only accounts eligible for all of them may be offered.
      row.expertGrant = intersectGrants(
        row.expertGrant,
        schema.expert_grant as ExpertGrant | undefined,
      );
      // A shared account must cover the scopes required by every card.
      row.schema = withUnionedScopes(row.schema, schema);
      row.targets.push({ request, key });
      row.selected = row.selected ?? request.selected[key];
    }
  }

  return [...rows.entries()].map(([key, row]) => {
    const provider = row.schema.credentials_provider![0];
    const service = credentialService(row.schema);
    const selected = row.selected;
    const selectedTargets = row.targets.flatMap(({ request, key }) => {
      const credential = request.selected[key];
      if (!credential) return [];
      return [
        {
          requestId: request.id,
          field: key,
          credentialId: credential.id,
          clear: () => request.onChange(key, undefined),
        },
      ];
    });
    const missing = row.targets.filter(
      ({ request, key }) => !request.selected[key],
    );
    // A later card may already hold a different account. Leave that choice
    // to the user rather than silently changing which account a tool uses.
    const conflict = selectedTargets.some(
      ({ credentialId }) => credentialId !== selected?.id,
    );
    return {
      key,
      iconId: service?.icon,
      provider,
      displayName:
        service?.name ?? service?.host ?? formatProviderName(provider),
      description: service
        ? `Access for ${service.host}`
        : (byName.get(provider)?.description ?? row.schema.description ?? null),
      schema: row.schema,
      selected: row.selected,
      expertGrant: row.expertGrant,
      hasUnansweredTarget: conflict || (!!selected && missing.length > 0),
      selectedTargets: row.targets.length > 1 ? selectedTargets : undefined,
      fillMissing:
        selected && missing.length > 0 && !conflict && !row.expertGrant
          ? () =>
              missing.forEach(({ request, key }) =>
                request.onChange(key, selected),
              )
          : undefined,
      rejectedCredentialIds: [
        ...new Set(
          row.targets.flatMap(({ request }) =>
            request.rejectedCredentialId ? [request.rejectedCredentialId] : [],
          ),
        ),
      ],
      select: (value?: CredentialsMetaInput) =>
        row.targets.forEach(({ request, key }) => request.onChange(key, value)),
      onConnected: (credentialId?: string) =>
        row.targets.forEach(({ request, key }) =>
          request.onConnected(key, credentialId),
        ),
    };
  });
}

/** Grant candidates eligible for both requirements. A requirement the server
 *  sent no candidates for — or one belonging to another expert — narrows the
 *  row to nothing rather than letting the other side's candidates through:
 *  offering an account for a requirement it was never cleared for would grant
 *  access the expert was not meant to have. */
export function intersectGrants(
  kept: ExpertGrant | undefined,
  incoming: ExpertGrant | undefined,
): ExpertGrant | undefined {
  const defined = kept ?? incoming;
  if (!defined) return undefined;
  if (!kept || !incoming || kept.expertId !== incoming.expertId) {
    return { expertId: defined.expertId, credentials: [] };
  }
  const eligible = new Set(incoming.credentials.map((c) => c.id));
  return {
    expertId: kept.expertId,
    credentials: kept.credentials.filter((c) => eligible.has(c.id)),
  };
}

/** Merges `incoming`'s scopes into `kept`, leaving every other schema field
 *  as the first card set it. */
function withUnionedScopes(
  kept: CredentialField[1],
  incoming: CredentialField[1],
): CredentialField[1] {
  const scopes = [
    ...new Set([
      ...(kept.credentials_scopes ?? []),
      ...(incoming.credentials_scopes ?? []),
    ]),
  ];
  return scopes.length > 0 ? { ...kept, credentials_scopes: scopes } : kept;
}
