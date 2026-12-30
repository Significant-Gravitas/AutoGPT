import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import {
  formatCredentialName,
  serviceName,
  type ServiceRef,
} from "@/components/contextual/IntegrationsPanel/helpers";

type Account = Pick<
  SharedCredentialMeta,
  "provider" | "type" | "title" | "username" | "host" | "is_managed"
>;

/** Which account or key a connection is: "Signs in as design@acme.com",
 *  "Acme payments · a key". */
export function accountLine(connection: Account) {
  if (connection.is_managed) return "Looked after by AutoGPT";
  const title = connection.title
    ? formatCredentialName(connection.title, connection.provider)
    : null;
  const account = connection.username || title;
  switch (connection.type) {
    case "oauth2":
    case "device_code":
      return account ? `Signs in as ${account}` : "A sign-in";
    case "user_password":
      return [title ?? connection.username, "a username and password"]
        .filter(Boolean)
        .join(" · ");
    default:
      return [title ?? connection.host, "a key"].filter(Boolean).join(" · ");
  }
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
