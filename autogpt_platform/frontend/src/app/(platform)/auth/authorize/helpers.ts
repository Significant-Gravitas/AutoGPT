import { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";

// offline_access asks for a refresh token, which every sign-in gets anyway,
// so it is no permission to check, show or send; the backend ignores it too.
const IGNORED_SCOPES = new Set(["offline_access"]);

export function requestedScopesOf(scope: string | null) {
  return (scope ?? "")
    .split(" ")
    .filter((s) => s !== "" && !IGNORED_SCOPES.has(s));
}

// The backend accepts https anywhere, http only on this computer, and an
// app's own link scheme, so the scheme says where the user ends up, as does
// https to the loopback interface.
const LOOPBACK_HOST = /^(localhost|127(\.\d{1,3}){3}|\[::1\])$/;

export function destinationOf(redirectURI: string) {
  try {
    const url = new URL(redirectURI);
    const web = url.protocol === "http:" || url.protocol === "https:";
    if (web && (url.protocol === "http:" || LOOPBACK_HOST.test(url.hostname)))
      return { kind: "computer", label: url.host };
    if (web) return { kind: "website", label: url.host };
    const scheme = redirectURI.toLowerCase().startsWith(`${url.protocol}//`)
      ? `${url.protocol}//`
      : url.protocol;
    return { kind: "app", label: scheme };
  } catch {
    return { kind: "website", label: redirectURI };
  }
}

function returnsToThisComputer(redirectURI: string) {
  try {
    return (
      destinationOf(redirectURI).kind === "computer" &&
      LOOPBACK_HOST.test(new URL(redirectURI).hostname)
    );
  } catch {
    return false;
  }
}

// The page that asks about "this computer" is true only of the instance's
// own app for it, asking for that connection and nothing else, with the
// browser sent back to the computer it is on. The backend says which app
// that is; its name is whatever it was registered with.
export function connectsThisComputer(
  app: { local_pc?: boolean },
  requestedScopes: string[],
  redirectURI: string,
) {
  return (
    app.local_pc === true &&
    requestedScopes.length === 1 &&
    requestedScopes[0] === APIKeyPermission.CONNECT_LOCAL_EXECUTOR &&
    returnsToThisComputer(redirectURI)
  );
}

// A limit, or a service that's down, is a moment's wait, not a missing app.
export function appInfoErrorTitle(status: number | undefined) {
  if (status === 400) return "Invalid Request";
  if (isBusyAnswer(status)) return "Try Again Shortly";
  return "Application Not Found";
}

export function isBusyAnswer(status: number | undefined) {
  return status === 429 || status === 503;
}

// Any program on the device can listen on a loopback port or take an app's
// link, so a verified name proves nothing about who gets the user back.
export function staysOnThisDevice(redirectURI: string) {
  return destinationOf(redirectURI).kind !== "website";
}

// Sign-in brings the person back to this same approval, the app's request
// unchanged, once they sign in with the account they meant.
export function logInAgainPath(approvalPath: string) {
  return `/login?next=${encodeURIComponent(approvalPath)}`;
}

// The marks this app ships for the hosts the backend verifies by default
// (oauth_verified_client_hosts in backend/util/settings.py). A host verified
// there but missing here keeps the placeholder.
const VERIFIED_CLIENT_LOGOS = [
  { host: "claude.ai", provider: "claude", fillsTile: true },
  { host: "chatgpt.com", provider: "openai", fillsTile: false },
];

// Only for a client the backend verified: any other could take a known name,
// and must not get that name's logo with it.
export function verifiedClientLogo(app: {
  client_host?: string | null;
  verified?: boolean;
}) {
  const host = app.client_host;
  if (!app.verified || !host) return null;
  return (
    VERIFIED_CLIENT_LOGOS.find(
      (logo) => host === logo.host || host.endsWith(`.${logo.host}`),
    ) ?? null
  );
}
