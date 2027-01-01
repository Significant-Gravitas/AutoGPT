import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV1ListAllExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  ELENA,
  GRACE,
  NICHOLAS,
  serveTeam,
  signInAs,
  signOut,
  workflow,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { ORG_ID, openCompany } from "@/app/(platform)/teams/__tests__/fixtures";
import { settled } from "@/app/(platform)/teams/__tests__/settled";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import LibraryPage from "../page";

vi.mock("posthog-js", () => ({ default: { capture: vi.fn() } }));

const PAGE = { total_pages: 1, current_page: 1, page_size: 20 };
const CHECKLIST = workflow({
  id: "lib-checklist",
  name: "New starter checklist",
  organization_id: ORG_ID,
  team_id: null,
});
const BANNERS = workflow({ id: "lib-banners", name: "Banner resizer" });

let asked: URLSearchParams[];
let onUrlUpdate: (update: UrlUpdateEvent) => void;

function serve(shelf: LibraryAgent[]) {
  serveTeam();
  server.use(
    getGetV2ListLibraryAgentsMockHandler(({ request }) => {
      const params = new URL(request.url).searchParams;
      asked.push(params);
      const agents =
        params.get("company_wide") === "true" ? shelf : [CHECKLIST, BANNERS];
      return { agents, pagination: { ...PAGE, total_items: agents.length } };
    }),
    getGetV2ListFavoriteLibraryAgentsMockHandler({
      agents: [],
      pagination: { ...PAGE, total_items: 0 },
    }),
    getGetV2ListLibraryFoldersMockHandler({
      folders: [],
      pagination: { ...PAGE, total_items: 0 },
    }),
    getGetV1ListAllExecutionsMockHandler([]),
  );
}

function openPage(searchParams = "") {
  const at = (address: string) => (
    <NuqsTestingAdapter
      searchParams={address}
      hasMemory
      onUrlUpdate={onUrlUpdate}
    >
      <LibraryPage />
    </NuqsTestingAdapter>
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const { rerender } = render(at(searchParams), { queryClient });
  return {
    goTo: (address: string) => rerender(at(address)),
    settled: () => settled(queryClient),
  };
}

beforeEach(() => {
  asked = [];
  onUrlUpdate = vi.fn();
  signInAs(GRACE);
});

afterEach(signOut);

describe("The Company-wide tab", () => {
  test("lists only what belongs to no team, those in folders too", async () => {
    serve([CHECKLIST]);
    openPage();
    expect(await screen.findByText("Banner resizer")).toBeDefined();

    await userEvent.click(screen.getByRole("tab", { name: "Company-wide" }));

    await waitFor(() =>
      expect(screen.queryByText("Banner resizer")).toBeNull(),
    );
    expect(await screen.findByText("New starter checklist")).toBeDefined();
    const sent = asked.find((params) => params.get("company_wide") === "true");
    expect(sent?.get("folder_id")).toBeNull();
    expect(sent?.get("include_root_only")).toBeNull();
    expect(onUrlUpdate).toHaveBeenLastCalledWith(
      expect.objectContaining({ queryString: "?tab=company-wide" }),
    );

    await userEvent.click(screen.getByRole("tab", { name: /^All/ }));
    expect(await screen.findByText("Banner resizer")).toBeDefined();
    expect(onUrlUpdate).toHaveBeenLastCalledWith(
      expect.objectContaining({ queryString: "" }),
    );
  });

  test("opens from All teams' link", async () => {
    serve([CHECKLIST]);
    openPage("?tab=company-wide");

    expect(
      await screen.findByRole("tab", { name: "Company-wide", selected: true }),
    ).toBeDefined();
    expect(await screen.findByText("New starter checklist")).toBeDefined();
    expect(screen.queryByText("Banner resizer")).toBeNull();
  });

  test("follows the address when a link leaves it", async () => {
    serve([CHECKLIST]);
    const { goTo } = openPage("?tab=company-wide");
    expect(await screen.findByText("New starter checklist")).toBeDefined();

    goTo("");
    expect(
      await screen.findByRole("tab", { name: /^All/, selected: true }),
    ).toBeDefined();
    expect(await screen.findByText("Banner resizer")).toBeDefined();

    goTo("?tab=company-wide");
    expect(
      await screen.findByRole("tab", { name: "Company-wide", selected: true }),
    ).toBeDefined();
  });

  test("leaves Favorites as it was picked, whatever the address loses", async () => {
    serve([CHECKLIST]);
    // Without one, its tab is off.
    server.use(
      getGetV2ListFavoriteLibraryAgentsMockHandler({
        agents: [BANNERS],
        pagination: { ...PAGE, total_items: 1 },
      }),
    );
    openPage("?tab=company-wide");
    expect(await screen.findByText("New starter checklist")).toBeDefined();

    const favorites = screen.getByRole<HTMLButtonElement>("tab", {
      name: /^Favorites/,
    });
    await waitFor(() => expect(favorites.disabled).toBe(false));
    await userEvent.click(favorites);
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(
        expect.objectContaining({ queryString: "" }),
      ),
    );
    expect(
      screen.getByRole("tab", { name: /^Favorites/, selected: true }),
    ).toBeDefined();
  });

  test("a link brings its list on screen, a press on the tab moves nothing", async () => {
    let answer = () => {};
    const isAsked = new Promise<void>((resolve) => (answer = resolve));
    serve([CHECKLIST]);
    server.use(
      http.get("/api/proxy/api/library/agents", async ({ request }) => {
        const isShelf = new URL(request.url).searchParams.has("company_wide");
        if (isShelf) await isAsked;
        return HttpResponse.json({
          agents: isShelf ? [CHECKLIST] : [BANNERS],
          pagination: { ...PAGE, total_items: 1 },
        });
      }),
    );
    openPage("?tab=company-wide");
    await screen.findByRole("tab", { name: "Company-wide" });
    const tabs = document.querySelector('[data-slot="library-tabs"]')!;
    const scrollIntoView = vi.fn();
    Object.assign(tabs, {
      scrollIntoView,
      // Down at the bottom of the window, as on a phone.
      getBoundingClientRect: () => ({ top: window.innerHeight }),
    });
    answer();

    expect(await screen.findByText("New starter checklist")).toBeDefined();
    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1));

    await userEvent.click(screen.getByRole("tab", { name: /^All/ }));
    expect(await screen.findByText("Banner resizer")).toBeDefined();
    await userEvent.click(screen.getByRole("tab", { name: "Company-wide" }));
    expect(await screen.findByText("New starter checklist")).toBeDefined();
    expect(scrollIntoView).toHaveBeenCalledTimes(1);
  });

  test.each([
    [
      "the owner",
      NICHOLAS,
      'Nothing company-wide yet. Save a workflow to "Acme · Company-wide" and everyone here can run and change it.',
    ],
    [
      "an admin",
      ELENA,
      'Nothing company-wide yet. Save a workflow to "Acme · Company-wide" and everyone here can run and change it.',
    ],
    [
      "a member",
      GRACE,
      "Nothing company-wide yet. Workflows that belong to all of Acme, not to one team, show here.",
    ],
  ])("says what it is for while empty, to %s", async (_who, person, line) => {
    signInAs(person);
    serve([]);
    openPage("?tab=company-wide");

    expect(await screen.findByText(line)).toBeDefined();
    expect(screen.queryByText("Your library is empty")).toBeNull();
  });

  test("a search that finds nothing isn't an empty shelf", async () => {
    serve([CHECKLIST]);
    server.use(
      http.get("/api/proxy/api/library/agents", ({ request }) => {
        const params = new URL(request.url).searchParams;
        asked.push(params);
        const agents =
          params.get("search_term") === "invoices" ? [] : [CHECKLIST];
        return HttpResponse.json({
          agents,
          pagination: { ...PAGE, total_items: agents.length },
        });
      }),
    );
    const page = openPage("?tab=company-wide");
    expect(await screen.findByText("New starter checklist")).toBeDefined();

    await userEvent.type(
      screen.getByPlaceholderText("Search workflows"),
      "invoices",
    );

    await waitFor(() =>
      expect(
        asked.some((params) => params.get("search_term") === "invoices"),
      ).toBe(true),
    );
    await page.settled();
    expect(screen.queryByText("New starter checklist")).toBeNull();
    expect(screen.queryByText(/Nothing company-wide yet/)).toBeNull();
  });

  test("never says there is nothing when the list can't be read", async () => {
    serve([CHECKLIST]);
    let isBroken = true;
    server.use(
      http.get("/api/proxy/api/library/agents", ({ request }) => {
        const isShelf = new URL(request.url).searchParams.has("company_wide");
        if (isShelf && isBroken) {
          return HttpResponse.json({ detail: "no" }, { status: 400 });
        }
        return HttpResponse.json({
          agents: [CHECKLIST],
          pagination: { ...PAGE, total_items: 1 },
        });
      }),
    );
    openPage("?tab=company-wide");

    expect(
      await screen.findByText("Couldn't load the company-wide workflows."),
    ).toBeDefined();
    expect(screen.queryByText(/Nothing company-wide yet/)).toBeNull();

    isBroken = false;
    await userEvent.click(screen.getByRole("button", { name: /try again/i }));
    expect(await screen.findByText("New starter checklist")).toBeDefined();
  });

  test.each([
    ["in a personal workspace", () => openCompany(true)],
    [
      "with organizations off",
      () => {
        process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
      },
    ],
  ])("isn't there %s, not even from a link", async (_where, arrange) => {
    arrange();
    serve([CHECKLIST]);
    openPage("?tab=company-wide");

    expect(await screen.findByText("Banner resizer")).toBeDefined();
    expect(screen.queryByRole("tab", { name: "Company-wide" })).toBeNull();
    expect(asked.some((params) => params.has("company_wide"))).toBe(false);
  });
});
