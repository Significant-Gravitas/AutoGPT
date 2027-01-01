import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  formatCredentialName,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";

import { kindOf } from "../connection-kind";
import { withoutWhat } from "../google-parts";
import { whatGoogleAllows } from "../google-reach";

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
  return username && username.toLowerCase() !== email?.toLowerCase()
    ? username
    : "you";
}

// An MCP server doesn't say which account somebody signed in with.
function isNameless({ provider, username }: CredentialsMetaResponse) {
  return provider === "mcp" && !username;
}

/** The grey line of one's own connection, under its name: "Signs in as you",
 *  "Signs in as you · without Calendar", "A sign-in", "A key". */
export function ownLine(
  connection: CredentialsMetaResponse,
  email: string | undefined,
) {
  switch (kindOf(connection)) {
    case "sign-in":
      if (isNameless(connection)) return "A sign-in";
      return `Signs in as ${actsAs(connection, email)}${withoutWhat(connection)}`;
    case "login":
      return "A username and password";
    default:
      return "A key";
  }
}

/** The same beside the service, before it is given: "signs in as you",
 *  "a sign-in", "a key". */
export function kindInSentence(
  connection: CredentialsMetaResponse,
  email: string | undefined,
) {
  switch (kindOf(connection)) {
    case "sign-in":
      return `${actsAs(connection, email) === "you" && !isNameless(connection) ? "signs in as you" : "a sign-in"}${withoutWhat(connection)}`;
    case "login":
      return "a username and password";
    default:
      return "a key";
  }
}

/** What others can do with a sign-in, for the services people know best. `as`
 *  is whom they act as: "you", or the account. */
export function whatTheyCanDo(connection: CredentialsMetaResponse, as: string) {
  const [your, contacts] =
    as === "you" ? ["your", "your contacts"] : ["its", "its contacts"];
  const say = (text: string) => ({ text });
  switch (connection.service ?? connection.provider) {
    case "google":
      return whatGoogleAllows(connection.scopes, { as, your });
    case "slack":
      return {
        text: `They can read ${your} channels, and send messages as ${as}`,
        detail: `They can also open, edit and delete ${your} files and canvases, including ones shared privately.`,
      };
    case "hubspot":
      return say(`They can read and change ${contacts} and deals`);
    case "github":
      return connection.scopes?.includes("repo") === false
        ? null
        : say(`They can read and change ${your} code`);
    default:
      return null;
  }
}

/** What the connect dialog opens to sign in to the same service again: an MCP
 *  server of our catalog has an entry of its own there. */
export function entryToConnect(connection: CredentialsMetaResponse) {
  return connection.mcp_catalog_entry || connection.provider;
}
