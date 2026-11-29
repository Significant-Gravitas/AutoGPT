import {
  expect,
  type Page,
  type Request,
  type Response,
} from "@playwright/test";
import { Key } from "../../services/storage/local-storage";
import type { Workflow } from "./library-organization";
import type { Org } from "./organizations";

// What the Library reads and shows: its requests and their answers, seen
// from outside the page, and the cards it shows as the active organization
// changes, recorded inside it.

/** The Library page's read of its list of workflows. */
export function isLibraryListRead(request: Request) {
  return (
    request.method() === "GET" &&
    new URL(request.url()).pathname === "/api/proxy/api/library/agents"
  );
}

/** The builder's read of the workflow it opens. */
export function isWorkflowRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/graphs/${workflow.graphID}`;
}

/** The workflow page's read of its Library entry. */
export function isLibraryEntryRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/library/agents/${workflow.libraryAgentID}`;
}

/** The Library entries an answer to a read of the list holds, or null when
 * its body can't be read. */
export async function entriesIn(response: Response) {
  try {
    const body = (await response.json()) as { agents: { id: string }[] };
    return body.agents.map((agent) => agent.id);
  } catch {
    return null;
  }
}

/** Waits for the Library to show its list: a workflow's card, or the empty
 * Library. Until then it shows a spinner, and a check that a workflow is
 * missing would pass whatever the list holds. */
export async function waitForLibraryList(page: Page) {
  await expect(
    page
      .getByTestId("library-agent-card")
      .first()
      .or(page.getByText("Your library is empty", { exact: true })),
    "the Library should show its list",
  ).toBeVisible();
}

interface Shown {
  /** The organization the app had active (what it keeps in local storage). */
  org: string | null;
  /** The Library entries of the cards on the page. */
  cards: string[];
}

/** Records the cards the page shows from now on: see `watchCards`. */
export async function watchCardsNow(page: Page) {
  await page.evaluate(watchCards, Key.ACTIVE_ORG);
}

/** Records the cards each page shows from its first paint on: see
 * `watchCards`. Add it before the navigation. */
export async function watchCardsFromFirstPaint(page: Page) {
  await page.addInitScript(watchCards, Key.ACTIVE_ORG);
}

/** What `watchCards` recorded in the page, in order. */
export async function shownCards(page: Page) {
  return page.evaluate(
    () =>
      (window as unknown as { __orgJourneyShown?: Shown[] })
        .__orgJourneyShown ?? [],
  );
}

// Runs in the page. Records, each time either changes, which organization
// the app has active (its local storage, under `activeOrgKey`) and which
// Library cards the page shows.
function watchCards(activeOrgKey: string) {
  const host = window as unknown as { __orgJourneyShown?: Shown[] };
  if (host.__orgJourneyShown) return;
  const shown: Shown[] = [];
  host.__orgJourneyShown = shown;
  let last: string | null = null;
  function activeOrg() {
    try {
      return window.localStorage.getItem(activeOrgKey);
    } catch {
      return null;
    }
  }
  function record() {
    const entry = {
      org: activeOrg(),
      cards: Array.from(
        document.querySelectorAll('[data-testid="library-agent-card"]'),
        (card) => card.getAttribute("data-agent-id") ?? "",
      ).sort(),
    };
    const key = JSON.stringify(entry);
    if (key === last) return;
    last = key;
    shown.push(entry);
  }
  new MutationObserver(record).observe(document, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["data-agent-id"],
  });
  record();
}

/** Whether the recording ever had `org` active: without that, a check of
 * what showed while it was would pass on nothing. */
export function seenActive(timeline: Shown[], org: Org) {
  return timeline.some((entry) => entry.org === org.id);
}

/** How often the page showed `workflow` while `org` was the active one. */
export function timesShownIn(timeline: Shown[], org: Org, workflow: Workflow) {
  return timeline.filter(
    (entry) =>
      entry.org === org.id && entry.cards.includes(workflow.libraryAgentID),
  ).length;
}

/**
 * What went wrong as the Library changed over from `stale` to `fresh` once
 * `org` became the active organization. The list may still hold `stale` in
 * the render that makes the switch, but it must clear before `fresh` comes,
 * never show the two together, and never bring `stale` back.
 */
export function staleShowings(
  timeline: Shown[],
  org: Org,
  stale: Workflow,
  fresh: Workflow,
) {
  const problems: string[] = [];
  let cleared = false;
  let seenStale = false;
  for (const { org: active, cards } of timeline) {
    if (active !== org.id) continue;
    const showsStale = cards.includes(stale.libraryAgentID);
    const showsFresh = cards.includes(fresh.libraryAgentID);
    if (showsStale && showsFresh) {
      problems.push(`${stale.name} beside ${fresh.name}`);
    } else if (showsStale && cleared) {
      problems.push(`${stale.name} back after the list had cleared`);
    } else if (showsFresh && seenStale && !cleared) {
      problems.push(`${stale.name} kept on show until ${fresh.name} came`);
    }
    if (showsStale) seenStale = true;
    if (!showsStale) cleared = true;
  }
  return problems;
}
