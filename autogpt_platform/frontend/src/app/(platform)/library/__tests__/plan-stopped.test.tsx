import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  PLAN_LINE,
  RUNNING,
  STOPPED,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
  workflow,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import {
  DESIGN,
  GENERAL,
  ORG_ID,
} from "@/app/(platform)/teams/__tests__/fixtures";
import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV2ListFavoriteLibraryAgentsMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import LibraryPage from "../page";

vi.mock("posthog-js", () => ({ default: { capture: vi.fn() } }));

const NONE = {
  pagination: {
    total_items: 0,
    total_pages: 1,
    current_page: 1,
    page_size: 20,
  },
};

function openPage(
  workflows: LibraryAgent[],
  ...plan: Parameters<typeof servePlan>
) {
  serveTeam({ workflows });
  servePlan(...plan);
  server.use(
    getGetV2ListFavoriteLibraryAgentsMockHandler({ agents: [], ...NONE }),
    getGetV2ListLibraryFoldersMockHandler({ folders: [], ...NONE }),
  );
  const queryClient = new QueryClient();
  render(
    <NuqsTestingAdapter hasMemory>
      <LibraryPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
  return queryClient;
}

const AUDIT = workflow({
  id: "11111111",
  name: "Brand audit",
  can_access_graph: true,
  can_delete: true,
});

/** The page once everything it asked for is on screen, the plan included. */
async function settled(queryClient: QueryClient) {
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

beforeEach(() => {
  // The day the plan ended gets its year once that is over.
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
  signInAs(GRACE);
});

afterEach(() => {
  vi.useRealTimers();
  signOut();
});

describe("Workflows once the plan has stopped", () => {
  test.each(STOPPED)(
    "imports, copies and chats about nothing (%s), and says why once",
    async (state, reason) => {
      openPage([AUDIT], state);
      const card = within(await screen.findByTestId("library-agent-card"));

      expect(
        await screen.findAllByRole("button", { name: /^Ask Nicholas/ }),
      ).toHaveLength(1);
      for (const button of [
        screen.getByRole<HTMLButtonElement>("button", { name: "Import" }),
        card.getByRole<HTMLButtonElement>("button", { name: "Chat" }),
      ]) {
        expect(button.disabled).toBe(true);
      }
      expect(
        card.getByRole<HTMLButtonElement>("button", { name: "See tasks" })
          .disabled,
      ).toBe(false);

      await userEvent.click(card.getByRole("button", { name: "More actions" }));
      const menu = within(await screen.findByRole("menu"));
      const copy = menu.getByRole("menuitem", {
        name: `Duplicate workflow ${reason}`,
      });
      expect(copy.getAttribute("aria-disabled")).toBe("true");
      expect(
        menu
          .getByRole("menuitem", { name: "Delete workflow" })
          .getAttribute("aria-disabled"),
      ).toBeNull();
    },
  );

  test.each(RUNNING)(
    "switches nothing off while work can start (%s)",
    async (state) => {
      const queryClient = openPage([AUDIT], state);

      await screen.findByTestId("library-agent-card");
      await settled(queryClient);
      expect(
        screen.getByRole<HTMLButtonElement>("button", { name: "Import" })
          .disabled,
      ).toBe(false);
      expect(screen.queryByTestId("read-only-reason")).toBeNull();
    },
  );

  test.each([
    ["ended", true],
    ["active", false],
  ] as const)(
    "a workflow another team shared, with the plan %s: Run is off: %s",
    async (state, isOff) => {
      syncMemberTeams(ORG_ID, [GENERAL, DESIGN]);
      server.use(
        http.get("/api/proxy/api/orgs/:orgId/grants/received", () =>
          HttpResponse.json([
            {
              id: "grant-1",
              agent_graph_id: "graph-ops",
              agent_graph_version: 1,
              follow_latest: true,
              principal_id: DESIGN.id,
              capability: "EXECUTE",
              credential_mode: "CONSUMER",
              graph_name: "Ops report",
              created_at: "2026-12-01T00:00:00Z",
            },
          ]),
        ),
      );
      const queryClient = openPage([AUDIT], state);
      const row = within(await screen.findByTestId("shared-with-teams-row"));
      await settled(queryClient);

      if (isOff) {
        const run = await row.findByRole<HTMLButtonElement>("button", {
          name: "Run Ops report",
        });
        expect(run.disabled).toBe(true);
      } else {
        expect(row.getByRole("link", { name: "Run Ops report" })).toBeDefined();
      }
      // The button, and on a phone the row itself.
      const inside = row.getAllByRole("link", {
        name: "Look inside Ops report",
      });
      expect(inside).toHaveLength(2);
      expect(inside.some((link) => link.className.includes("md:hidden"))).toBe(
        true,
      );
      for (const link of inside) {
        expect(link.getAttribute("href")).toContain("flowID=graph-ops");
      }
    },
  );

  test("chats on the person's own AI connection without a plan", async () => {
    openPage([AUDIT], "none", { hasOwnConnection: true });
    const card = within(await screen.findByTestId("library-agent-card"));

    await screen.findByRole("button", { name: /^Ask Nicholas/ });
    expect(
      card.getByRole<HTMLButtonElement>("button", { name: "Chat" }).disabled,
    ).toBe(false);
    expect(
      screen.getByRole<HTMLButtonElement>("button", { name: "Import" })
        .disabled,
    ).toBe(true);
  });

  test("builds nothing from the empty page, but opens the Marketplace", async () => {
    openPage([], "ended");

    expect(await screen.findByText(PLAN_LINE)).toBeDefined();
    expect(
      (
        await screen.findByRole<HTMLButtonElement>("button", {
          name: "Build a workflow",
        })
      ).disabled,
    ).toBe(true);
    expect(
      screen.getByRole("link", { name: "Browse marketplace" }),
    ).toBeDefined();
  });
});
