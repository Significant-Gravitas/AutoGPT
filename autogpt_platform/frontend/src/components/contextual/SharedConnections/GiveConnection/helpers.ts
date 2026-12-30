import { joinNames } from "@/app/(platform)/teams/people";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  formatCredentialName,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";

export type OwnConnection = Pick<
  CredentialsMetaResponse,
  | "id"
  | "provider"
  | "type"
  | "title"
  | "username"
  | "host"
  | "is_managed"
  | "service"
  | "service_name"
  | "service_icon"
>;

export function isSignIn(connection: Pick<OwnConnection, "type">) {
  return connection.type === "oauth2";
}

/** "nicholas@acme.com", or the name a key was given. */
export function accountName(connection: OwnConnection) {
  const title = connection.title
    ? formatCredentialName(connection.title, connection.provider)
    : null;
  return connection.username || title || serviceName(connection);
}

/** Why it can't be given, as far as the page knows. A trigger that uses it is
 *  only found out by asking. */
export function whyItStays(connection: OwnConnection) {
  if (connection.is_managed) return "Looked after by AutoGPT.";
  if (connection.provider === "codex" || connection.type === "device_code")
    return "Stays with the account that made it.";
  return null;
}

/** "you", or the account, where it isn't the one the person signs in with. */
export function actsAs(connection: OwnConnection, email: string | undefined) {
  const { username } = connection;
  return username?.includes("@") &&
    username.toLowerCase() !== email?.toLowerCase()
    ? username
    : "you";
}

/** The grey line of one's own connection, under its name: "Signs in as you",
 *  "A key". */
export function ownLine(connection: OwnConnection, email: string | undefined) {
  switch (connection.type) {
    case "oauth2":
    case "device_code":
      return `Signs in as ${actsAs(connection, email)}`;
    case "user_password":
      return "A username and password";
    default:
      return "A key";
  }
}

/** What others can do with a sign-in, for the services people know best. */
export function whatTheyCanDo(connection: OwnConnection, isTheirs: boolean) {
  const [your, contacts] = isTheirs
    ? ["your", "your contacts"]
    : ["its", "its contacts"];
  switch (connection.service ?? connection.provider) {
    case "google":
      return `They can read and send ${your} mail, and change ${your} calendar`;
    case "slack":
      return `They can read and post in ${your} channels`;
    case "hubspot":
      return `They can read and change ${contacts} and deals`;
    case "github":
      return `They can read and change ${your} code`;
    default:
      return null;
  }
}

// More people than these are counted, not named.
const NAMED = 3;

interface WhoArgs {
  // By first name, without the person. Null while they aren't known.
  others: string[] | null;
  memberCount: number;
  // As a sentence says it.
  name: string;
}

/** "Priya, Jonas and Quinn", or "All 200 members of Finance". */
export function whoWill({ others, memberCount, name }: WhoArgs) {
  return others && others.length > 0 && others.length <= NAMED
    ? joinNames(others)
    : `All ${memberCount} members of ${name}`;
}
