import { CHAT_IMAGE_TOKEN_PREFIXES } from "../../helpers/chatImageTokens";
import type { ArtifactRef } from "../../store";
import type { CopilotChatSurface } from "../CopilotChatActionsProvider/useCopilotChatActions";

const PAGE_PATH =
  /^\/pages\/([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})\/?(?:[?#].*)?$/;
const FULL_PAGE_ID =
  /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const MARKDOWN_LINK = /(?<!!)\[([^\]]*)\]\(\s*<?([^)\s>]+)>?\s*\)/g;
const BARE_URL = /https?:\/\/[^\s<>()[\]]+/g;
const PAGE_LINK_IMAGE_PREFIX = CHAT_IMAGE_TOKEN_PREFIXES.pageLink;

export function pageArtifactRef(pageID: string, title: string): ArtifactRef {
  return {
    id: pageID,
    title,
    mimeType: null,
    sourceUrl: `/pages/${pageID}`,
    origin: "agent",
    page: true,
  };
}

/** Whether the chat's reader can open its pages: a shared chat's can't open the owner's. */
export function pagesOpenIn(
  chatSurface: CopilotChatSurface | undefined,
): boolean {
  return chatSurface !== "share";
}

/** Page links as their text, for a reader who can't open them. */
export function unlinkPages(text: string, origin = appOrigin()): string {
  return text.replace(MARKDOWN_LINK, (link, label: string, url: string) =>
    pageLinkTarget(url, origin) ? label || "Page" : link,
  );
}

/** A link to a page, which the chat draws as the page's title. */
export function pageLinkMarkdown(pageID: string, title: string): string {
  return `[${title.replace(/[[\]]/g, "")}](/pages/${pageID})`;
}

/** The pages a message links to, once each: `/pages/<id>` or this app's own URL. */
export function extractPageArtifacts(
  text: string,
  origin = appOrigin(),
): ArtifactRef[] {
  const byID = new Map<string, ArtifactRef>();
  for (const [, label, url] of text.matchAll(MARKDOWN_LINK)) {
    const pageID = pageLinkTarget(url, origin);
    if (pageID && !byID.has(pageID))
      byID.set(pageID, pageArtifactRef(pageID, label.trim() || "Page"));
  }
  for (const [url] of text.replace(MARKDOWN_LINK, "").matchAll(BARE_URL)) {
    const pageID = pageLinkTarget(url, origin);
    if (pageID && !byID.has(pageID))
      byID.set(pageID, pageArtifactRef(pageID, "Page"));
  }
  return Array.from(byID.values());
}

/** Page links as image tokens, which the renderer draws as a `PageLink`. */
export function resolvePageLinks(text: string, origin = appOrigin()): string {
  return text.replace(MARKDOWN_LINK, (link, label: string, url: string) => {
    const pageID = pageLinkTarget(url, origin);
    return pageID
      ? `![${label || "Page"}](${PAGE_LINK_IMAGE_PREFIX}${pageID})`
      : link;
  });
}

/** The page id a `resolvePageLinks` token names, or null. */
export function pageLinkID(src: string): string | null {
  if (!src.startsWith(PAGE_LINK_IMAGE_PREFIX)) return null;
  const pageID = src.slice(PAGE_LINK_IMAGE_PREFIX.length);
  return FULL_PAGE_ID.test(pageID) ? pageID : null;
}

function appOrigin(): string {
  return typeof window === "undefined" ? "" : window.location.origin;
}

function pageLinkTarget(url: string, origin: string): string | null {
  const path =
    origin && url.startsWith(`${origin}/`) ? url.slice(origin.length) : url;
  return PAGE_PATH.exec(path)?.[1] ?? null;
}
