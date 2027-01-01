import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

type Connection = Pick<
  CredentialsMetaResponse,
  "type" | "provider" | "mcp_auth_scheme"
>;

/** What a connection is for the person who reads about it. A key or a login
 *  pasted for an MCP server is stored as a sign-in, and marked. */
export function kindOf({ type, mcp_auth_scheme }: Connection) {
  if (mcp_auth_scheme) return mcp_auth_scheme === "basic" ? "login" : "key";
  if (type === "oauth2" || type === "device_code") return "sign-in";
  return type === "user_password" ? "login" : "key";
}

/** Whether removing it signs it out at the service, as far as the page knows:
 *  not every MCP server lets us. */
export function isSignedOutWhenRemoved(connection: Connection) {
  return kindOf(connection) === "sign-in" && connection.provider !== "mcp";
}
