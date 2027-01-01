// The route crawl's check of the title in a page's tab after a full load.
// A page names its tab in Next's metadata or, for a name only the browser
// knows (a workflow's), with a <title> it renders. React applies Next's
// metadata <title> last on a full load, overwriting any title an effect set
// (#17588), so the check reads the title once React has put it in place.

/** The title in the page's tab, as the page has it. */
export interface TabTitle {
  title: string;
  /** Whether React has put the document's title in place yet. */
  placed: boolean;
  /** The last title the page's own code set through document.title, by
   *  the path it set it on. */
  setByPage: Partial<Record<string, string>>;
}

/**
 * Runs in each page before the page's own scripts (an init script) and
 * keeps the last title they set through document.title on each path, so a
 * title a page set that didn't last fails on any page.
 */
export function recordTitlesSet() {
  if ("__routeCrawlTitlesSet" in window) return;
  const titlesSet: Partial<Record<string, string>> = {};
  Object.defineProperty(window, "__routeCrawlTitlesSet", {
    value: titlesSet,
    configurable: true,
  });
  let owner: object | null = Object.getPrototypeOf(document);
  while (owner && !Object.getOwnPropertyDescriptor(owner, "title")) {
    owner = Object.getPrototypeOf(owner);
  }
  const title = owner && Object.getOwnPropertyDescriptor(owner, "title");
  const setTitle = title?.set;
  if (!owner || !title || !setTitle) return;
  Object.defineProperty(owner, "title", {
    ...title,
    set(this: Document, value: string) {
      titlesSet[location.pathname] = String(value);
      setTitle.call(this, value);
    },
  });
}

/** Runs in the page: the title in its tab, and whether React put it there. */
export function readTabTitle(): TabTitle {
  // The tab shows the first <title> in the HTML namespace. document.title can
  // leave a name out of it (services/analytics/page-title.ts).
  const element = Array.from(document.getElementsByTagName("title")).find(
    (candidate) => candidate instanceof HTMLTitleElement,
  );
  // React marks a <title> it has put in place with an own property named
  // "__reactMarker$" and a random key. The name is React's internal one:
  // __tests__/tab-title.test.tsx fails if a React upgrade renames it.
  const placed =
    element !== undefined &&
    Object.keys(element).some((key) => key.startsWith("__reactMarker$"));
  const setByPage =
    (
      window as unknown as {
        __routeCrawlTitlesSet?: Partial<Record<string, string>>;
      }
    ).__routeCrawlTitlesSet ?? {};
  const title = element?.text.trim().replace(/\s+/g, " ") ?? "";
  return { title, placed, setByPage: { ...setByPage } };
}

/** Whether React has put the title in place, and it is `expected`. */
export function hasSettledOn(tab: TabTitle, expected: string | RegExp) {
  return tab.placed && titleMatches(tab.title, expected);
}

/**
 * What is wrong with the title in the tab of a page that should end up
 * showing `expected` on `path`: a title other than that one, and a title
 * the page set on that path itself through document.title, which its tab
 * no longer shows, or which Next's metadata is still to overwrite.
 *
 * A right title React hasn't put in place yet, on a page that set none
 * itself, is no problem: it is the server's, which React keeps. React puts
 * Next's metadata in place at its lowest priority, so on a busy page that
 * can take seconds.
 */
export function tabTitleProblems(
  tab: TabTitle,
  expected: string | RegExp,
  path: string,
) {
  const problems: string[] = [];
  if (!titleMatches(tab.title, expected)) {
    problems.push(
      `its tab says ${JSON.stringify(tab.title)}, not ${describeTitle(expected)}`,
    );
  }
  const lastSet = tab.setByPage[path];
  if (lastSet !== undefined && (!tab.placed || lastSet !== tab.title)) {
    problems.push(
      `it set its tab's title to ${JSON.stringify(lastSet)} through document.title, which Next's metadata overwrites once React puts it in place (#17588): give the page its title in its metadata`,
    );
  }
  return problems;
}

function titleMatches(title: string, expected: string | RegExp) {
  return typeof expected === "string"
    ? title === expected
    : expected.test(title);
}

function describeTitle(expected: string | RegExp) {
  return typeof expected === "string"
    ? JSON.stringify(expected)
    : `one matching ${expected}`;
}
