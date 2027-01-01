import { getGetV2ListLibraryAgentsMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2ListStoreAgentsMockHandler,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { StoreAgentDetails } from "@/app/api/__generated__/models/storeAgentDetails";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { MarketplaceStep } from "./MarketplaceStep";

const storeAgent = {
  slug: "seo-writer",
  agent_name: "SEO Blog Writer",
  agent_image: "",
  creator: "acme",
  creator_avatar: "",
  sub_heading: "Writes optimized blog posts",
  description: "",
  runs: 10,
  rating: 5,
  agent_graph_id: "graph-1",
} as StoreAgent;

function renderMarketplace(
  overrides: Partial<Parameters<typeof MarketplaceStep>[0]> = {},
) {
  const onSubmit = vi.fn();
  const onSkip = vi.fn();
  render(
    <>
      <MarketplaceStep
        name="Otto"
        color="rose-300"
        submitted={null}
        isFinal={false}
        isSubmitting={false}
        onSubmit={onSubmit}
        onSkip={onSkip}
        {...overrides}
      />
      <Toaster />
    </>,
  );
  return { onSubmit, onSkip };
}

describe("MarketplaceStep", () => {
  test("shows Skipped when the marketplace step was skipped", () => {
    renderMarketplace({ submitted: [] });
    expect(screen.getByText("Skipped")).toBeDefined();
    expect(
      screen.queryByRole("textbox", {
        name: "Search marketplace and library workflows",
      }),
    ).toBeNull();
  });

  test("skip and empty continue both submit no workflows", async () => {
    const { onSubmit, onSkip } = renderMarketplace();
    await userEvent.click(screen.getByRole("button", { name: "That's it" }));
    expect(onSubmit).toHaveBeenCalledWith([]);

    await userEvent.click(screen.getByRole("button", { name: "Skip" }));
    expect(onSkip).toHaveBeenCalled();
  });

  test("raises the expert itself when it is the flow's last beat", async () => {
    const { onSubmit } = renderMarketplace({ isFinal: true });
    await userEvent.click(
      screen.getByRole("button", { name: "Bring Otto to life" }),
    );
    expect(onSubmit).toHaveBeenCalledWith([]);
  });

  test("shows only three default marketplace workflows", async () => {
    server.use(
      getGetV2ListStoreAgentsMockHandler({
        agents: [
          { ...storeAgent, agent_name: "Workflow 1", slug: "wf-1" },
          { ...storeAgent, agent_name: "Workflow 2", slug: "wf-2" },
          { ...storeAgent, agent_name: "Workflow 3", slug: "wf-3" },
          { ...storeAgent, agent_name: "Workflow 4", slug: "wf-4" },
        ],
        pagination: {
          total_items: 4,
          total_pages: 1,
          current_page: 1,
          page_size: 3,
        },
      }),
      getGetV2ListLibraryAgentsMockHandler({
        agents: [
          { id: "lib-agent-1", name: "Library Workflow" } as LibraryAgent,
        ],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 3,
        },
      }),
    );
    renderMarketplace();

    expect(await screen.findByText("Workflow 1")).toBeDefined();
    expect(screen.getByText("Workflow 2")).toBeDefined();
    expect(screen.getByText("Workflow 3")).toBeDefined();
    expect(screen.queryByText("Workflow 4")).toBeNull();
    expect(screen.queryByText("Library Workflow")).toBeNull();
    expect(screen.getAllByRole("button", { name: "Add" })).toHaveLength(3);
  });

  test("searches marketplace and library workflows, then attaches both", async () => {
    // Rows only for the typed query: the debounced search replaces the empty
    // query's list, and a click on a row it replaced is lost.
    server.use(
      getGetV2ListStoreAgentsMockHandler(({ request }) => ({
        agents: searchesFor(request, "search_query", "seo") ? [storeAgent] : [],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 3,
        },
      })),
      getGetV2ListLibraryAgentsMockHandler(({ request }) => ({
        agents: searchesFor(request, "search_term", "seo")
          ? [{ id: "lib-agent-1", name: "Local SEO" } as LibraryAgent]
          : [],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 3,
        },
      })),
      getGetV2GetSpecificAgentMockHandler({
        store_listing_version_id: "listing-version-42",
        slug: "seo-writer",
        agent_name: "SEO Blog Writer",
        creator: "acme",
      } as StoreAgentDetails),
    );
    const { onSubmit } = renderMarketplace();

    await userEvent.type(
      screen.getByRole("textbox", {
        name: "Search marketplace and library workflows",
      }),
      "seo",
    );

    expect(await screen.findByText("SEO Blog Writer")).toBeDefined();
    expect(await screen.findByText("Local SEO")).toBeDefined();
    expect(screen.queryByText("Marketplace skill")).toBeNull();
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Add" }))[0],
    );
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: /Remove SEO Blog Writer/ }),
      ).toBeDefined(),
    );
    await userEvent.click(await screen.findByRole("button", { name: "Add" }));
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: /Remove Local SEO/ }),
      ).toBeDefined(),
    );
    await userEvent.click(screen.getByRole("button", { name: "That's it" }));

    expect(onSubmit).toHaveBeenCalledWith([
      expect.objectContaining({
        kind: "workflow",
        source: "marketplace",
        id: "listing-version-42",
        name: "SEO Blog Writer",
      }),
      expect.objectContaining({
        kind: "workflow",
        source: "library",
        id: "lib-agent-1",
        name: "Local SEO",
      }),
    ]);
  });

  // An expert has a workflow once.
  test.each([
    ["the Marketplace", 0, "listing-version-42"],
    ["the library", 1, "lib-agent-1"],
  ])(
    "takes a workflow that is in both places once, from %s",
    async (_place, row, id) => {
      const onePage = {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 3,
      };
      server.use(
        getGetV2ListStoreAgentsMockHandler({
          agents: [storeAgent],
          pagination: onePage,
        }),
        getGetV2ListLibraryAgentsMockHandler({
          agents: [
            {
              id: "lib-agent-1",
              name: "My copy",
              graph_id: storeAgent.agent_graph_id,
            } as LibraryAgent,
          ],
          pagination: onePage,
        }),
        getGetV2GetSpecificAgentMockHandler({
          store_listing_version_id: "listing-version-42",
        } as StoreAgentDetails),
      );
      const { onSubmit } = renderMarketplace();
      await screen.findByText("SEO Blog Writer");
      await screen.findByText("My copy");

      await userEvent.click(
        screen.getAllByRole("button", { name: "Add" })[row],
      );
      await waitFor(() =>
        expect(screen.getAllByRole("button", { name: "Added" })).toHaveLength(
          2,
        ),
      );
      await userEvent.click(screen.getByRole("button", { name: "That's it" }));
      expect(onSubmit).toHaveBeenCalledWith([expect.objectContaining({ id })]);
    },
  );
});

function searchesFor(request: Request, param: string, query: string) {
  return new URL(request.url).searchParams.get(param) === query;
}
