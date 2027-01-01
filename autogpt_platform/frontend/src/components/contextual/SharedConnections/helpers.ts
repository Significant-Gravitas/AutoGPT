import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import {
  formatCredentialName,
  serviceName,
  type ServiceRef,
} from "@/components/contextual/IntegrationsPanel/helpers";

import { kindOf } from "./connection-kind";
import { withoutWhat } from "./google-parts";

type Account = Pick<
  SharedCredentialMeta,
  | "id"
  | "provider"
  | "service"
  | "service_name"
  | "type"
  | "title"
  | "username"
  | "host"
  | "is_managed"
  | "scopes"
  | "mcp_auth_scheme"
>;

/** Which account or key a connection is: "Signs in as design@acme.com",
 *  "Signs in as design@acme.com · without Calendar", "Acme payments · a key".
 *  `workflows`: whose needs count, for what is only partly allowed. */
export function accountLine(
  connection: Account,
  workflows: ExpertWorkflowRef[] = [],
) {
  if (connection.is_managed) return "Looked after by AutoGPT";
  const title = connection.title
    ? formatCredentialName(connection.title, connection.provider)
    : null;
  const account = connection.username || title;
  switch (kindOf(connection)) {
    case "sign-in":
      // Its name is the server's, not an account's.
      if (connection.provider === "mcp" && !connection.username)
        return [title, "a sign-in"].filter(Boolean).join(" · ");
      return `${account ? `Signs in as ${account}` : "A sign-in"}${withoutWhat(connection, workflows)}`;
    case "login":
      return [title ?? connection.username, "a username and password"]
        .filter(Boolean)
        .join(" · ");
    default:
      return [title ?? connection.host, "a key"].filter(Boolean).join(" · ");
  }
}

/** "Google, design@acme.com": tells two connections to one service apart. */
export function connectionName(connection: Account) {
  const title = connection.title
    ? formatCredentialName(connection.title, connection.provider)
    : null;
  return [
    serviceName(connection),
    connection.username || title || connection.host,
  ]
    .filter(Boolean)
    .join(", ");
}

/** "Quinn uses it", after the account in one line. */
export function whoUsesIt(expertNames: string[], nobody: string) {
  switch (expertNames.length) {
    case 0:
      return nobody;
    case 1:
      return `${expertNames[0]} uses it`;
    case 2:
      return `${expertNames[0]} and ${expertNames[1]} use it`;
    default:
      return `${expertNames.length} experts use it`;
  }
}

interface Users {
  kind: "you" | "team" | "organization";
  name: string;
  // Null while it isn't known.
  memberCount: number | null;
}

/** Who may use a connection made for a team or the organization. */
export function whoCanUseIt({ kind, name, memberCount }: Users) {
  const place = `${kind === "team" ? "in" : "at"} ${name}`;
  if (memberCount === null) return `Everyone ${place} can use it.`;
  return memberCount === 1
    ? `You're the only one ${place} so far. Everyone who joins can use it.`
    : `All ${memberCount} members of ${name} can use it.`;
}

/** What a connection made for a team is for, where it has none yet. */
export function whatOneIsFor(inSentence: string, canChoose: boolean) {
  return `A connection made for ${inSentence} can be used by everyone in it${canChoose ? ", and by the experts you choose" : ""}.`;
}

/** "Design's team admins, and Acme's owner and admins in this team": they
 *  "can connect one". */
export function whoConnects(teamName: string, orgName: string) {
  return `${teamInSentence(teamName, "The team")}'s team admins, and ${orgName}'s owner and admins in this team`;
}

const NAMES = new Intl.ListFormat("en-GB", { type: "conjunction" });
// More than these are counted, not named.
const NAMED = 3;

interface KeptArgs {
  own: ServiceRef[];
  shared: ServiceRef[];
  orgName: string;
}

/** What stays connected when one is removed: "Stripe, and Acme's Slack". */
export function whatIsKept({ own, shared, orgName }: KeptArgs) {
  const count = own.length + shared.length;
  if (count === 0) return null;
  if (count > NAMED) return `The other ${count} connections`;
  return [
    NAMES.format(own.map(serviceName)),
    shared.length > 0
      ? `${orgName}'s ${NAMES.format(shared.map(serviceName))}`
      : "",
  ]
    .filter(Boolean)
    .join(", and ");
}
