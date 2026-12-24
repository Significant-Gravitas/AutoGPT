// Playwright builds only (`NEXT_PUBLIC_PW_TEST=true`): a journey sets this
// cookie to a Cookiebot domain group id before the app loads, and the app then
// runs with that consent manager as a build with NEXT_PUBLIC_COOKIEBOT_CBID
// would: requests read it from their Cookie header, and the browser once the
// page has hydrated (PwCookiebot.tsx loads uc.js; rendering goes through
// useConsentManagerConfigured), so it never changes server-rendered HTML. The
// journey answers uc.js itself. The app never writes the cookie, and any other
// build never reads it: the check below is a constant there.
export const PW_COOKIEBOT_COOKIE = "autogpt-pw-cookiebot";

const DOMAIN_GROUP_ID =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function readPwCookiebotCBID(
  cookieHeader: string | null | undefined,
): string {
  if (process.env.NEXT_PUBLIC_PW_TEST !== "true") return "";
  if (!cookieHeader) return "";
  const prefix = `${PW_COOKIEBOT_COOKIE}=`;
  const value = cookieHeader
    .split(";")
    .map((part) => part.trim())
    .find((part) => part.startsWith(prefix))
    ?.slice(prefix.length);
  return value && DOMAIN_GROUP_ID.test(value) ? value : "";
}
