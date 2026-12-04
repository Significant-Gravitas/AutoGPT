// No native imports, so tests can load this without a phone.

const AUTHORITY = "https://login.microsoftonline.com/common/oauth2/v2.0";
export const MICROSOFT_TOKEN_URL = `${AUTHORITY}/token`;
// Registered as a "Mobile and desktop" address on the app's own Microsoft
// client, a public one, so the app swaps the code with no secret.
export const MICROSOFT_REDIRECT_URI = "autogpt-app://auth/microsoft";
// Who the person is, nothing more: the web connects Microsoft 365.
const SCOPE = "openid profile email";

interface AuthorizeArgs {
  clientID: string;
  state: string;
  /** The SHA-256 of the nonce the server will get. */
  nonceHash: string;
  codeChallenge: string;
}

/** Microsoft's sign-in page, for personal and work accounts alike. */
export function microsoftAuthorizeURL(args: AuthorizeArgs) {
  return `${AUTHORITY}/authorize?${formBody({
    client_id: args.clientID,
    response_type: "code",
    response_mode: "query",
    redirect_uri: MICROSOFT_REDIRECT_URI,
    scope: SCOPE,
    state: args.state,
    nonce: args.nonceHash,
    code_challenge: args.codeChallenge,
    code_challenge_method: "S256",
    // A personal and a work account can share an address.
    prompt: "select_account",
  })}`;
}

/** The token request's body for the code Microsoft sent back. */
export function microsoftTokenRequest(args: {
  clientID: string;
  code: string;
  codeVerifier: string;
}) {
  return formBody({
    client_id: args.clientID,
    grant_type: "authorization_code",
    code: args.code,
    redirect_uri: MICROSOFT_REDIRECT_URI,
    code_verifier: args.codeVerifier,
    scope: SCOPE,
  });
}

export type MicrosoftReturn =
  | { code: string }
  | "cancelled"
  /** An error from Microsoft, a stray state, or no code. */
  | null;

/** What Microsoft's sign-in page sent back to the app. */
export function parseMicrosoftReturn(
  url: string,
  state: string,
): MicrosoftReturn {
  if (!url.startsWith(MICROSOFT_REDIRECT_URI)) return null;
  const params = readQuery(url.slice(MICROSOFT_REDIRECT_URI.length));
  if (!params || params.state !== state) return null;
  // Declined on Microsoft's page.
  if (params.error === "access_denied") return "cancelled";
  if (params.error || !params.code) return null;
  return { code: params.code };
}

/** The ID token in Microsoft's token answer. */
export function readIDToken(body: unknown) {
  const token = (body as { id_token?: unknown } | null)?.id_token;
  return typeof token === "string" && token ? token : null;
}

/** Base64 to the URL-safe form PKCE's challenge takes. */
export function base64URL(base64: string) {
  return base64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function formBody(fields: Record<string, string>) {
  return Object.entries(fields)
    .map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(value)}`)
    .join("&");
}

function readQuery(rest: string) {
  if (rest && !rest.startsWith("?")) return null;
  const params: Record<string, string> = {};
  for (const pair of rest.slice(1).split("#")[0].split("&")) {
    if (!pair) continue;
    const [key, ...value] = pair.split("=");
    try {
      params[decodeURIComponent(key)] = decodeURIComponent(
        value.join("=").replace(/\+/g, " "),
      );
    } catch {
      return null;
    }
  }
  return params;
}
