import { isLocalStoreMediaUrl } from "./store-media";

// The routes that answer with a file kept here: a workspace file, one in a
// shared run or chat, and the chat's own image tokens, which it never loads.
const OWN_FILE_PATH =
  /^(?:(?:\/api\/proxy)?\/api\/(?:workspace\/files\/[\w-]+\/(?:download|preview)|public\/shared\/(?:chats\/)?[\w-]+\/files\/[\w-]+\/download)|\/chat-token\/(?:credential-mention|workspace-link)\/.+)$/;

/** How a picture, video or sound named by a message or an output may show:
 *  drawn, as a link to click, or as its name only. */
export type MediaTreatment = "draw" | "link" | "name";

export function treatMedia(
  url: string,
  { allowOutside }: { allowOutside: boolean },
): MediaTreatment {
  const parsed = parseUrl(url, siteOrigin());
  if (!parsed) return "name";
  // Part of the text itself, or held by the browser: nothing is requested.
  if (parsed.protocol === "data:" || parsed.protocol === "blob:") return "draw";
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:")
    return "name";
  if (isOwnSite(parsed)) {
    const isOwnFile =
      OWN_FILE_PATH.test(parsed.pathname) || isLocalStoreMediaUrl(url);
    return isOwnFile ? "draw" : "name";
  }
  if (parsed.username || parsed.password) return "name";
  return allowOutside && parsed.protocol === "https:" ? "draw" : "link";
}

// A picture in a node, a style's `url()`, a link, or an escape that could spell one:
// Mermaid has its own, `#58;` and `#colon;`.
const MAY_NAME_AN_ADDRESS = /@\s*\{|https?:|\/\/|url|@import|\\|&|#\w+;/i;

/** Whether drawing the diagram could load something its text names. */
export function diagramMayLoad(source: string): boolean {
  return MAY_NAME_AN_ADDRESS.test(source);
}

/** Whether the address is this site's or its API's, each on its own port. */
export function isOwnSite(url: URL): boolean {
  return [
    siteOrigin(),
    process.env.NEXT_PUBLIC_FRONTEND_BASE_URL,
    process.env.NEXT_PUBLIC_AGPT_SERVER_URL,
  ].some((own) => {
    const parsed = own ? parseFullUrl(own) : null;
    return parsed !== null && hostOf(parsed) === hostOf(url);
  });
}

/** A web address with its slashes written out: "https:a.png" is a path of the
 *  page it's on. */
export function parseFullUrl(url: string): URL | null {
  return /^https?:\/\//i.test(url) ? parseUrl(url) : null;
}

function parseUrl(url: string, base?: string): URL | null {
  try {
    return new URL(url, base);
  } catch {
    return null;
  }
}

function siteOrigin(): string | undefined {
  return typeof window === "undefined" ? undefined : window.location.origin;
}

// `www.` leads to the same site (middleware.ts). `port` is empty for the
// scheme's own, so http and https are one host.
function hostOf(url: URL): string {
  const name = url.hostname.replace(/\.$/, "").replace(/^www\./, "");
  return `${name}:${url.port}`;
}
