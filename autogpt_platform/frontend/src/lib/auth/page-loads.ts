import { APIError } from "better-auth/api";

// Links and provider redirects a person follows, which sign them in or change
// their account when they open. The browser shows each one as a page.
const FOLLOWED_AS_PAGES = new Set(["/verify-email", "/callback/:id"]);

/** For the refusal, so the browser never shows it again for a real open. */
export const NOT_A_PAGE_LOAD_HEADERS = { "Cache-Control": "no-store" };

/** Whether the browser is opening a page. One that doesn't say, such as an
 *  older browser or a mail app, counts as opening one. A page loaded ahead of
 *  time doesn't until the person opens it, when the browser asks again. */
export function isPageLoad(headers: Headers | null | undefined): boolean {
  const destination = headers?.get("sec-fetch-dest");
  if (destination && destination !== "document") return false;
  const purpose = headers?.get("sec-purpose") ?? headers?.get("purpose");
  return !purpose?.toLowerCase().includes("prefetch");
}

/** Refuses the paths above when they are opened as anything but a page, before
 *  anything reads the link, so it still works when it is. */
export function assertFollowedAsPage(
  path: string | undefined,
  headers: Headers | null | undefined,
) {
  if (!path || !FOLLOWED_AS_PAGES.has(path) || isPageLoad(headers)) return;
  throw new APIError(
    "FORBIDDEN",
    { code: "OPEN_AS_PAGE", message: "Open this link in your browser." },
    NOT_A_PAGE_LOAD_HEADERS,
  );
}
