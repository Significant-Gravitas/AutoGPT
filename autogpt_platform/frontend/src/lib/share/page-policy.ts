const SHARED_PAGE = /^\/share\//;

// Pictures and icons that ship with the app, and what next/image makes of them.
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

const OTHER_SOURCES = [
  "data:",
  "blob:",
  // A large upload redirects to storage. A redirect is matched by its host
  // alone, so this path, which nothing has, lets no other picture there load.
  "https://storage.googleapis.com/only-after-a-redirect",
  // How the cookie banner counts that it was shown.
  "https://imgsct.cookiebot.com/1.gif",
];

export function isSharedPage(pathname: string): boolean {
  return SHARED_PAGE.test(pathname);
}

/** The Content-Security-Policy of a page anyone can open by its link. It names
 *  every place a picture may come from, by its path on this site. The rest is
 *  what `next.config.mjs` sends for every other page. */
export function sharedPagePolicy(requestHost: string | null): string {
  const sources = [
    ...ownHosts(requestHost).flatMap(ownSources),
    ...apiSources(),
    ...OTHER_SOURCES,
  ];
  return `frame-ancestors 'self'; img-src ${[...new Set(sources)].join(" ")}`;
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
  const hosts = [
    requestHost,
    hostOf(process.env.BETTER_AUTH_URL),
    hostOf(process.env.NEXT_PUBLIC_FRONTEND_BASE_URL),
  ];
  return hosts.filter(isHost);
}

function apiSources(): string[] {
  const api = parseURL(process.env.NEXT_PUBLIC_AGPT_SERVER_URL);
  if (!api) return [];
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

// Only what a host can hold, so a header never adds a rule of its own.
function isHost(host: string | null): host is string {
  return host !== null && /^[a-z0-9_.-]+(?::\d+)?$/i.test(host);
}
