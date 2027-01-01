import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { namePartsLacking } from "@/components/contextual/SharedConnections/google-parts";
import type { CredentialsMetaResponse } from "@/lib/autogpt-server-api/types";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";

import { isSystemCredential } from "../helpers";

/** Where a workflow runs: its team's connections and the organization's can
 *  be used there, besides the person's own. */
export interface RunPlace {
  orgID: string;
  orgName: string;
  orgAvatarUrl: string | null | undefined;
  /** Null in General, which has no connections of its own. Its name is null
   *  where it couldn't be read. */
  team: { id: string; name: string | null } | null;
  /** What the team and the organization have couldn't be read. */
  isUnread: boolean;
  /** The service a trigger is registered at: the server does that with the
   *  person's own connection only. */
  ownOnly: string | null;
  /** What the team and the organization have as the server knows it now. Null
   *  where it can't be read. */
  readSharedAgain: () => Promise<SharedCredentialMeta[] | null>;
}

/** The team as a sentence says it, or `instead`. */
export function teamOf({ team }: RunPlace, instead: string) {
  return team?.name ? teamInSentence(team.name, instead) : instead;
}

/** Where a trigger is registered with it. */
export const NEEDS_YOUR_OWN = "A trigger needs a connection of your own.";

/** Whether the team may have more for a service than is offered. */
export function isUnreadFor(provider: string, place: RunPlace) {
  return place.isUnread && place.ownOnly !== provider;
}

const SHAREABLE = ["oauth2", "api_key", "user_password"];
// An MCP server's goes by its address, and ChatGPT's stays with its account.
const NOT_SHAREABLE = ["mcp", "codex"];

/** Whether a connection that serves here could be made for others. */
export function canBeShared(provider: string, types: string[]) {
  return (
    !NOT_SHAREABLE.includes(provider) &&
    types.some((type) => SHAREABLE.includes(type))
  );
}

/** In place of "Finance has none." where that isn't known. */
export function couldNotLoad(place: RunPlace) {
  return `Couldn't load ${place.team ? teamOf(place, "the team") : place.orgName}'s connections.`;
}

export type Whose = "yours" | "team" | "organization" | "platform";

type Owned = Pick<
  CredentialsMetaResponse,
  "owner_type" | "title" | "is_system"
>;

export function whoseIs(credential: Owned): Whose {
  if (credential.owner_type === "TEAM") return "team";
  if (credential.owner_type === "ORG") return "organization";
  return isSystemCredential(credential) ? "platform" : "yours";
}

/** "Finance's", "Yours", "Acme's". */
export function whoseLabel(whose: Whose, place: RunPlace) {
  switch (whose) {
    case "team":
      return `${teamOf(place, "The team")}'s`;
    case "organization":
      return `${place.orgName}'s`;
    case "platform":
      return "AutoGPT's";
    default:
      return "Yours";
  }
}

export interface Offered extends Owned {
  id: string;
  provider: string;
  type: string;
  scopes?: string[];
}

interface ShortArgs {
  /** All that are connected for the service, and the ones that fit. */
  all: Offered[];
  fitting: { id: string }[];
  scopes: string[] | undefined;
  serviceName: string;
  place: RunPlace;
}

/** "Design's Google is connected without Calendar.", for a sign-in that is
 *  there and doesn't allow what the workflow needs: the team's before the
 *  organization's. Null without one. */
export function whatFallsShort({
  all,
  fitting,
  scopes = [],
  serviceName,
  place,
}: ShortArgs) {
  const short = all.filter(
    (each) =>
      each.owner_type &&
      // One to another MCP server, not one that allows too little.
      each.type === "oauth2" &&
      each.provider !== "mcp" &&
      !fitting.some(({ id }) => id === each.id),
  );
  const nearest = short.find((each) => whoseIs(each) === "team") ?? short[0];
  if (!nearest) return null;
  const whose = whoseIs(nearest);
  const parts = namePartsLacking(
    {
      id: nearest.id,
      provider: nearest.provider,
      type: "oauth2",
      scopes: nearest.scopes ?? null,
    },
    scopes,
  );
  return {
    whose,
    sentence: `${whoseLabel(whose, place)} ${serviceName} ${parts ? `is connected without ${parts}` : "doesn't allow everything this workflow needs"}.`,
  };
}

/** The person's connections with the team's and the organization's behind
 *  them, by provider. `shared` is null when it couldn't be read. */
export function withShared(
  own: CredentialsProvidersContextType,
  shared: SharedCredentialMeta[] | null,
  ownOnly: string | null,
): CredentialsProvidersContextType {
  const providers = { ...own };
  for (const [name, provider] of Object.entries(own)) {
    const fitting = (shared ?? []).filter((each) => each.provider === name);
    if (!provider || name === ownOnly) continue;
    if (shared && fitting.length === 0) continue;
    providers[name] = {
      ...provider,
      hasUnreadShared: shared === null,
      savedCredentials: [
        // One that was just given away can still be on the person's own list.
        ...provider.savedCredentials.filter(
          (own) => !fitting.some(({ id }) => id === own.id),
        ),
        ...fitting.map(toSavedCredential),
      ],
    };
  }
  return providers;
}

/** The person's own again, of such a list. */
export function withoutShared(
  providers: CredentialsProvidersContextType,
): CredentialsProvidersContextType {
  return Object.fromEntries(
    Object.entries(providers).map(([name, provider]) => [
      name,
      provider && {
        ...provider,
        hasUnreadShared: false,
        savedCredentials: provider.savedCredentials.filter(
          ({ owner_type }) => !owner_type,
        ),
      },
    ]),
  );
}

function toSavedCredential(
  shared: SharedCredentialMeta,
): CredentialsMetaResponse {
  return {
    id: shared.id,
    provider: shared.provider,
    type: shared.type as CredentialsMetaResponse["type"],
    title: shared.title ?? undefined,
    scopes: shared.scopes ?? undefined,
    username: shared.username ?? undefined,
    host: shared.host ?? undefined,
    is_system: false,
    is_managed: shared.is_managed,
    mcp_auth_scheme: shared.mcp_auth_scheme,
    owner_type: shared.owner_type,
  };
}
