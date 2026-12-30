import userEvent from "@testing-library/user-event";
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
import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV2ListFavoriteLibraryAgentsMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";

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
  render(
    <NuqsTestingAdapter hasMemory>
      <LibraryPage />
    </NuqsTestingAdapter>,
  );
}

const AUDIT = workflow({
  id: "11111111",
  name: "Brand audit",
  can_access_graph: true,
  can_delete: true,
});

beforeEach(() => signInAs(GRACE));

afterEach(signOut);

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
      openPage([AUDIT], state);

      await screen.findByTestId("library-agent-card");
      expect(
        screen.getByRole<HTMLButtonElement>("button", { name: "Import" })
          .disabled,
      ).toBe(false);
      expect(screen.queryByTestId("read-only-reason")).toBeNull();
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
