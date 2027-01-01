import { joinNames } from "@/app/(platform)/teams/people";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  formatCredentialName,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";

import { whatGoogleAllows, withoutWhat } from "../google-parts";

export function isSignIn(connection: CredentialsMetaResponse) {
  return connection.type === "oauth2";
}

/** "design@acme.com", or the name a key was given. */
export function accountName(connection: CredentialsMetaResponse) {
  const title = connection.title
    ? formatCredentialName(connection.title, connection.provider)
    : null;
  return connection.username || title || serviceName(connection);
}

/** Why it can't be given, as far as the page knows. A trigger that uses it is
 *  only found out by asking. */
export function whyItStays(connection: CredentialsMetaResponse) {
  if (connection.is_managed) return "Looked after by AutoGPT.";
  if (connection.provider === "codex" || connection.type === "device_code")
    return "Stays with the account that made it.";
  return null;
}

/** "you", or the account, where it isn't the one the person signs in with. */
export function actsAs(
  connection: CredentialsMetaResponse,
  email: string | undefined,
) {
  const { username } = connection;
  return username?.includes("@") &&
    username.toLowerCase() !== email?.toLowerCase()
    ? username
    : "you";
}

/** The grey line of one's own connection, under its name: "Signs in as you",
 *  "Signs in as you · without Calendar", "A key". */
export function ownLine(
  connection: CredentialsMetaResponse,
  email: string | undefined,
) {
  switch (connection.type) {
    case "oauth2":
    case "device_code":
      return `Signs in as ${actsAs(connection, email)}${withoutWhat(connection)}`;
    case "user_password":
      return "A username and password";
    default:
      return "A key";
  }
}

/** What others can do with a sign-in, for the services people know best. */
export function whatTheyCanDo(
  connection: CredentialsMetaResponse,
  isTheirs: boolean,
) {
  const [your, contacts] = isTheirs
    ? ["your", "your contacts"]
    : ["its", "its contacts"];
  switch (connection.service ?? connection.provider) {
    case "google": {
      const allowed = whatGoogleAllows(connection.scopes, your);
      return allowed && `They can ${allowed}`;
    }
    case "slack":
      return `They can read and post in ${your} channels`;
    case "hubspot":
      return `They can read and change ${contacts} and deals`;
    case "github":
      return connection.scopes?.includes("repo") === false
        ? null
        : `They can read and change ${your} code`;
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
