const SHARED_PAGE = /^\/share\//i;

// Pictures and icons that ship with the app, and what next/image makes of them.
// `/_next/image` also answers for the other sites `next.config.mjs` lists under
// `images`, and a policy can't tell those apart: it doesn't read the query. A
// picture in a message or an output can't name it (`media-sources.ts`); one in a
// diagram can, and then this site fetches it, not the visitor's browser.
const BUNDLED_PATHS = [
  "/_next/image",
  "/_next/static/media/",
  "/autogpt-characters/",
  "/experts/",
  "/images/",
  "/integrations/",
  "/autogpt-logo-dark-bg.png",
  "/autogpt-logo-light-bg.png",
  "/apple-touch-icon.png",
  "/favicon.ico",
  "/favicon-dev.ico",
  "/favicon-local.ico",
];

const UPLOAD_PATHS = ["/store/media/", "/store/submissions/media/"];
const SHARED_FILE_PATH = "/api/proxy/api/public/shared/";

// A large upload redirects to storage, a host everyone's buckets share. After a
// redirect only the host counts; asked for directly, the path has to match too.
// A bucket's name has three characters or more and starts with a letter or a
// digit, so nobody can ever have this one and nothing is there to ask for.
const STORAGE_AFTER_A_REDIRECT = "https://storage.googleapis.com/_";

const OTHER_SOURCES = [
  "data:",
  "blob:",
  STORAGE_AFTER_A_REDIRECT,
  // How the cookie banner counts that it was shown.
  "https://imgsct.cookiebot.com/1.gif",
];

export function isSharedPage(pathname: string): boolean {
  return SHARED_PAGE.test(pathname);
}

/** The Content-Security-Policy of a page anyone can open by its link. It names
 *  every place a picture, a video or a sound may come from, by its path on this
 *  site, and keeps styles and fonts to this site. Together that is all a diagram
 *  in a message can load, however it writes an address. The rest is what
 *  `next.config.mjs` sends for every other page. */
export function sharedPagePolicy(requestHost: string | null): string {
  const hosts = ownHosts(requestHost);
  const sources = [
    ...hosts.filter(canBeNamed).flatMap(ownSources),
    // This site by the one name that always works, which allows all of it.
    ...(hosts.every(canBeNamed) ? [] : ["'self'"]),
    ...apiSources(requestHost),
    ...OTHER_SOURCES,
  ];
  const places = [...new Set(sources)].join(" ");
  return [
    "frame-ancestors 'self'",
    `img-src ${places}`,
    `media-src ${places}`,
    // Next, the cookie banner and a diagram write styles into the page.
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self' data:",
    "object-src 'none'",
  ].join("; ");
}

function ownSources(host: string): string[] {
  const uploads = ["/api", "/api/proxy/api", relativeAPIPath()]
    .filter((path) => path !== null)
    .flatMap((path) => UPLOAD_PATHS.map((upload) => `${path}${upload}`));
  return [...BUNDLED_PATHS, ...uploads, SHARED_FILE_PATH].map(
    (path) => `${host}${path}`,
  );
}

// 'self' can't carry a path, so the site is named: as the visitor reached it,
// and as it's set up, in case a proxy in between changed the Host header.
function ownHosts(requestHost: string | null): string[] {
  const configured = [
    hostOf(process.env.BETTER_AUTH_URL),
    hostOf(process.env.NEXT_PUBLIC_FRONTEND_BASE_URL),
  ].filter((host) => host !== null);
  return [requestHost ?? "", ...configured];
}

function apiSources(requestHost: string | null): string[] {
  const api = parseURL(process.env.NEXT_PUBLIC_AGPT_SERVER_URL);
  // On this site's own host, `'self'` is there already.
  if (!api || (api.host === requestHost && !canBeNamed(api.host))) return [];
  // Nothing narrower matches it, and without it no upload would show.
  if (!canBeNamed(api.host)) return [api.protocol];
  return UPLOAD_PATHS.map((path) => `${api.origin}${folderOf(api)}${path}`);
}

// The single container's API is a path of the site itself.
function relativeAPIPath(): string | null {
  const url = process.env.NEXT_PUBLIC_AGPT_SERVER_URL;
  return url?.startsWith("/") ? url.replace(/\/$/, "") : null;
}

function folderOf(url: URL): string {
  return url.pathname.replace(/\/$/, "");
}

function hostOf(url: string | undefined): string | null {
  return parseURL(url)?.host ?? null;
}

function parseURL(url: string | undefined): URL | null {
  return url && URL.canParse(url) ? new URL(url) : null;
}

// A policy has no way to write an IPv6 address or a name with "_". Anything else
// that isn't a host never gets in either, so a header can't add a rule.
function canBeNamed(host: string): boolean {
  return /^[a-z0-9.-]+(?::\d+)?$/i.test(host);
}
