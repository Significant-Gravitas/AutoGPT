import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

type Connection = Pick<
  CredentialsMetaResponse,
  "type" | "provider" | "mcp_auth_scheme"
>;

/** What a connection is for the person who reads about it. A key or a login
 *  pasted for an MCP server is stored as a sign-in and marked. The ones pasted
 *  before there was a mark can't be told from a sign-in: "untold". */
export function kindOf({ type, provider, mcp_auth_scheme }: Connection) {
  if (mcp_auth_scheme) return mcp_auth_scheme === "basic" ? "login" : "key";
  if (type === "oauth2" || type === "device_code")
    return provider === "mcp" ? "untold" : "sign-in";
  return type === "user_password" ? "login" : "key";
}

/** Whether whoever uses it acts as somebody at the service, as far as the page
 *  knows. */
export function isSignIn(connection: Connection) {
  return ["sign-in", "untold"].includes(kindOf(connection));
}
