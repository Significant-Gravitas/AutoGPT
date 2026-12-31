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
  const native = findTitleProperty();
  if (!native) return;
  Object.defineProperty(document, "title", {
    configurable: true,
    enumerable: true,
    get: () =>
      findTabTitle()?.getAttribute(PLAIN_TITLE_ATTRIBUTE) ??
      native.get?.call(document),
    set: (text: string) => {
      const title = findTabTitle();
      if (title?.hasAttribute(PLAIN_TITLE_ATTRIBUTE)) {
        title.setAttribute(PLAIN_TITLE_ATTRIBUTE, text);
      }
      native.set?.call(document, text);
    },
  });
}

/** The one the tab shows: the first in the document. */
function findTabTitle() {
  return document.querySelector("title");
}

function findTitleProperty() {
  let owner: object | null = Object.getPrototypeOf(document);
  while (owner) {
    const property = Object.getOwnPropertyDescriptor(owner, "title");
    if (property) return property;
    owner = Object.getPrototypeOf(owner);
  }
}

// As this loads, so before anything that needs the attribute can render.
if (typeof document !== "undefined") answerWithPlainTitle();
