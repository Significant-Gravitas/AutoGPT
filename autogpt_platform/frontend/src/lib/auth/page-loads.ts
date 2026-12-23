import { APIError } from "better-auth/api";

// Links and provider redirects a person follows, which sign them in or change
// their account when they open. The browser shows each one as a page.
const FOLLOWED_AS_PAGES = new Set(["/verify-email", "/callback/:id"]);

/** Whether the browser is opening a page. One that doesn't say, such as an
 *  older browser or a mail app, counts as opening one. */
export function isPageLoad(headers: Headers | null | undefined): boolean {
  const destination = headers?.get("sec-fetch-dest");
  return !destination || destination === "document";
}

/** Refuses the paths above when they are opened as anything but a page, before
 *  anything reads the link, so it still works when it is. */
export function assertFollowedAsPage(
  path: string | undefined,
  headers: Headers | null | undefined,
) {
  if (!path || !FOLLOWED_AS_PAGES.has(path) || isPageLoad(headers)) return;
  throw new APIError("FORBIDDEN", {
    code: "OPEN_AS_PAGE",
    message: "Open this link in your browser.",
  });
}
