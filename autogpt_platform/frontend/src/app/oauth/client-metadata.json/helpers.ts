// This route's URL is AutoGPT's OAuth client ID at a server that reads Client
// ID Metadata Documents. The backend sends the same one:
// CLIENT_METADATA_PATH in backend/api/features/mcp/client_metadata_document.py.
const CLIENT_METADATA_PATH = "/oauth/client-metadata.json";

// Where an MCP server's sign-in comes back to, as the backend asks for it.
const MCP_CALLBACK_PATH = "/auth/integrations/mcp_callback";

export function clientMetadataDocument(frontendURL: string) {
  const origin = new URL(frontendURL).origin;
  return {
    client_id: `${origin}${CLIENT_METADATA_PATH}`,
    client_name: "AutoGPT",
    client_uri: "https://agpt.co",
    logo_uri: `${origin}/apple-touch-icon.png`,
    redirect_uris: [`${origin}${MCP_CALLBACK_PATH}`],
    grant_types: ["authorization_code", "refresh_token"],
    response_types: ["code"],
    // A published document can hold no secret: the code is redeemed with
    // PKCE alone.
    token_endpoint_auth_method: "none",
    token_endpoint_auth_methods_supported: ["none"],
    application_type: "web",
  };
}
