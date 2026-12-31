export const SITE_TITLE = "AutoGPT Platform";

/** On a `<title>` with a name somebody gave: the same title without it, which
 *  is all a script gets to read. */
export const PLAIN_TITLE_ATTRIBUTE = "data-plain-title";

/**
 * Answers `document.title` with the plain title, while the tab shows the whole
 * one. The analytics and ads tags read it for each page view and conversion,
 * and the ads tag takes no other title.
 */
function answerWithPlainTitle() {
  const title = Object.getOwnPropertyDescriptor(Document.prototype, "title");
  Object.defineProperty(document, "title", {
    configurable: true,
    enumerable: true,
    // The first one in the document is the tab's.
    get: () =>
      document.querySelector("title")?.getAttribute(PLAIN_TITLE_ATTRIBUTE) ??
      title?.get?.call(document),
    set: (text: string) => title?.set?.call(document, text),
  });
}

// As this loads, so before anything that needs the attribute can render.
if (typeof document !== "undefined") answerWithPlainTitle();
