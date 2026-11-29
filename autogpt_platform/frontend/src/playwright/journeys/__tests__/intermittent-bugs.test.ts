import { describe, expect, it } from "vitest";
import {
  INTERMITTENT_BUGS,
  noteIntermittentBug,
  sortVisitProblems,
} from "../intermittent-bugs";
import { listAppRoutes } from "../route-table";

// #16925's error, as React throws it.
const HYDRATION_HTML =
  "Minified React error #418; visit https://react.dev/errors/418?args[]=HTML&args[]= for the full message";

function seen(path: string, what = HYDRATION_HTML) {
  return { type: "known bug seen", description: `#16925 on ${path}: ${what}` };
}

describe("the intermittent bugs", () => {
  it("know a page by the crawl's path for it, query and all", () => {
    expect(noteIntermittentBug(HYDRATION_HTML, "/build?flowID=0f3b")).toEqual(
      seen("/build"),
    );
    expect(noteIntermittentBug(HYDRATION_HTML, "/builder")).toBeUndefined();
    // No page isn't the root page.
    expect(noteIntermittentBug(HYDRATION_HTML, "")).toBeUndefined();
  });

  it("know a share link by its own path, token and all", () => {
    const run = "/share/8563a595-6bdc-489b-8b71-be1d2baccf9b";
    const chat = "/share/chat/1f6e0c1a-4d1b-4e5c-9a43-0d7a9e6c2b17";
    expect(noteIntermittentBug(HYDRATION_HTML, run)).toEqual(seen(run));
    expect(noteIntermittentBug(HYDRATION_HTML, chat)).toEqual(seen(chat));
    // Neither a page under a share link nor the share folder itself is one.
    expect(noteIntermittentBug(HYDRATION_HTML, `${run}/x`)).toBeUndefined();
    expect(noteIntermittentBug(HYDRATION_HTML, "/share")).toBeUndefined();
  });

  it("each list pages of the app, matched whole", () => {
    const routes = listAppRoutes();
    for (const bug of INTERMITTENT_BUGS) {
      // A global or sticky pattern remembers where it last matched.
      expect(bug.pages.flags + bug.problem.flags).not.toMatch(/[gy]/);
      const pages = routes.filter((route) => bug.pages.test(route));
      expect(pages, `#${bug.issue} lists no page of the app`).not.toEqual([]);
      // A page whose last segment is a parameter (/share/[token]) has other
      // values of it, so only a static last segment can be overrun.
      const around = pages.flatMap((page) => [
        ...(/\]$/.test(page) ? [] : [`${page}x`]),
        `${page}/x`,
        `/x${page}`,
      ]);
      expect(
        around.filter((path) => bug.pages.test(path)),
        `#${bug.issue} matches paths that merely contain a page it lists`,
      ).toEqual([]);
    }
  });
});

describe("a route crawl visit's problems", () => {
  // The error as the guard collects it from the page at `url`.
  function collectedOn(url: string) {
    return `pageerror on ${url}: ${HYDRATION_HTML}`;
  }

  it("note a problem its checks found on a page the bug has been seen on, and keep one found on any other", () => {
    const other = "its content never showed: an empty page";
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/home",
        checks: [HYDRATION_HTML, other],
        collected: [],
      }),
    ).toEqual({ problems: [other], notes: [seen("/home")] });
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/library",
        checks: [HYDRATION_HTML],
        collected: [],
      }),
    ).toEqual({ problems: [HYDRATION_HTML], notes: [] });
  });

  it("go by the page its checks ran on: a visit to / that ends up on /library still fails on #418 there", () => {
    // Sent on there by a redirect, or left there by a landing that failed.
    const collected = [collectedOn("http://localhost:3000/library")];
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/library",
        checks: [HYDRATION_HTML],
        collected,
      }),
    ).toEqual({ problems: [HYDRATION_HTML, ...collected], notes: [] });
  });

  it("keep what the guard collected as it is, even where the checks ran on a page the bug has been seen on", () => {
    // /account-closed sends an open account on to /home. The guard decided
    // this error against /account-closed, where it happened.
    const collected = [collectedOn("http://localhost:3000/account-closed")];
    expect(
      sortVisitProblems({
        checkedOn: "http://localhost:3000/home",
        checks: [],
        collected,
      }),
    ).toEqual({ problems: collected, notes: [] });
  });

  it("note nothing for a visit that got no tab", () => {
    expect(
      sortVisitProblems({
        checkedOn: undefined,
        checks: [HYDRATION_HTML],
        collected: [],
      }),
    ).toEqual({ problems: [HYDRATION_HTML], notes: [] });
  });
});
