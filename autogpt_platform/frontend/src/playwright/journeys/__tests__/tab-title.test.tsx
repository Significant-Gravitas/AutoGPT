import { render, waitFor } from "@testing-library/react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
} from "vitest";
import {
  hasSettledOn,
  readTabTitle,
  recordTitlesSet,
  type TabTitle,
  tabTitleProblems,
} from "../tab-title";

const FILES = "Files – AutoGPT Platform";
const APP = "AutoGPT Platform";
const WORKFLOW = /^.+ - Library - AutoGPT Platform$/;
const SET_ITSELF =
  "it set its tab's title to \"Files – AutoGPT Platform\" through document.title, which Next's metadata overwrites once React puts it in place (#17588): give the page its title in its metadata";

function tab(overrides: Partial<TabTitle> = {}): TabTitle {
  return { title: FILES, placed: true, setByPage: {}, ...overrides };
}

describe("the route crawl's check of a page's tab title", () => {
  it("passes the page's own title once React has put it in place", () => {
    expect(hasSettledOn(tab(), FILES)).toBe(true);
    expect(tabTitleProblems(tab(), FILES, "/artifacts")).toEqual([]);
  });

  it("fails a tab that ended up with another title", () => {
    const generic = tab({ title: APP });
    expect(hasSettledOn(generic, FILES)).toBe(false);
    expect(tabTitleProblems(generic, FILES, "/artifacts")).toEqual([
      'its tab says "AutoGPT Platform", not "Files – AutoGPT Platform"',
    ]);
  });

  it("matches a title that names the page's data by its pattern", () => {
    const named = tab({ title: "Adder - Library - AutoGPT Platform" });
    const loading = tab({ title: "Library – AutoGPT Platform" });
    expect(hasSettledOn(named, WORKFLOW)).toBe(true);
    expect(tabTitleProblems(named, WORKFLOW, "/library/agents/1")).toEqual([]);
    expect(tabTitleProblems(loading, WORKFLOW, "/library/agents/1")).toEqual([
      'its tab says "Library – AutoGPT Platform", not one matching /^.+ - Library - AutoGPT Platform$/',
    ]);
  });

  it("waits for React to put a title in place, but passes the server's right one if it hasn't yet", () => {
    const early = tab({ placed: false });
    expect(hasSettledOn(early, FILES)).toBe(false);
    expect(tabTitleProblems(early, FILES, "/artifacts")).toEqual([]);
    expect(tabTitleProblems(tab({ placed: false }), APP, "/artifacts")).toEqual(
      ['its tab says "Files – AutoGPT Platform", not "AutoGPT Platform"'],
    );
  });

  it("fails a title the page set itself and lost, even where the page is expected to keep the app's (#17588)", () => {
    const lost = tab({ title: APP, setByPage: { "/artifacts": FILES } });
    expect(tabTitleProblems(lost, APP, "/artifacts")).toEqual([SET_ITSELF]);
  });

  it("fails a title the page set itself before React put Next's in place, which is still to overwrite it", () => {
    const pending = tab({
      placed: false,
      setByPage: { "/artifacts": FILES },
    });
    expect(tabTitleProblems(pending, FILES, "/artifacts")).toEqual([
      SET_ITSELF,
    ]);
  });

  it("judges only a title the page set on the page it lands on, and keeps one the tab still shows", () => {
    const kept = tab({ setByPage: { "/artifacts": FILES } });
    const beforeRedirect = tab({
      title: APP,
      setByPage: { "/profile/dashboard": FILES },
    });
    expect(tabTitleProblems(kept, FILES, "/artifacts")).toEqual([]);
    expect(
      tabTitleProblems(beforeRedirect, APP, "/settings/creator-dashboard"),
    ).toEqual([]);
  });
});

describe("reading the tab's title in the page", () => {
  let owner: object;
  let original: PropertyDescriptor;

  beforeEach(() => {
    let candidate: object | null = Object.getPrototypeOf(document);
    while (candidate && !Object.getOwnPropertyDescriptor(candidate, "title")) {
      candidate = Object.getPrototypeOf(candidate);
    }
    if (!candidate) throw new Error("the document has no title property");
    owner = candidate;
    original = Object.getOwnPropertyDescriptor(owner, "title")!;
  });

  afterEach(() => {
    Object.defineProperty(owner, "title", original);
    delete (window as { __routeCrawlTitlesSet?: unknown })
      .__routeCrawlTitlesSet;
    document.querySelectorAll("title").forEach((element) => element.remove());
  });

  it("keeps the last title the page's code set on each path, and still sets it", () => {
    recordTitlesSet();
    document.title = "Loading…";
    document.title = FILES;

    expect(document.title).toBe(FILES);
    expect(readTabTitle()).toEqual({
      title: FILES,
      placed: false,
      setByPage: { [location.pathname]: FILES },
    });
  });

  it("reads what the tab shows where scripts get a title without a name", () => {
    document.head.append(
      Object.assign(document.createElement("title"), {
        text: "Workflows \u00b7  Acme\n – AutoGPT Platform",
      }),
    );
    Object.defineProperty(document, "title", {
      configurable: true,
      get: () => "Workflows – AutoGPT Platform",
    });
    onTestFinished(() => void Reflect.deleteProperty(document, "title"));

    expect(readTabTitle().title).toBe("Workflows · Acme – AutoGPT Platform");
  });

  // The mark is React's internal __reactMarker$ property: this fails if a
  // React upgrade renames it, before the crawl waits on it for every page.
  it("sees a title React rendered as one it put in place", async () => {
    const { unmount } = render(<title>{FILES}</title>);

    await waitFor(() =>
      expect(readTabTitle()).toEqual({
        title: FILES,
        placed: true,
        setByPage: {},
      }),
    );
    unmount();
  });
});
