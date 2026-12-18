import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

const push = vi.fn();
const listAgents = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/build",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

vi.mock("@/app/api/__generated__/endpoints/library/library", () => ({
  useGetV2ListLibraryAgentsInfinite: (...args: unknown[]) =>
    listAgents(...args),
}));

import { OpenWorkflowMenu } from "../OpenWorkflowMenu";

function workflow(id: string, name: string, graphId = `graph-${id}`) {
  return {
    id,
    graph_id: graphId,
    name,
    updated_at: new Date("2026-01-02T00:00:00Z"),
  };
}

function result(overrides: Record<string, unknown> = {}) {
  return {
    data: {
      pages: [
        {
          status: 200,
          data: {
            agents: [
              workflow("1", "Weekly report"),
              workflow("2", "Lead sync"),
            ],
            pagination: { current_page: 1, total_pages: 1 },
          },
        },
      ],
    },
    fetchNextPage: vi.fn(),
    hasNextPage: false,
    isFetchingNextPage: false,
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
    ...overrides,
  };
}

beforeEach(() => {
  push.mockReset();
  listAgents.mockReset();
  listAgents.mockReturnValue(result());
});

afterEach(() => {
  cleanup();
});

async function openMenu() {
  const user = userEvent.setup();
  render(<OpenWorkflowMenu />);
  await user.click(screen.getByRole("button", { name: "Open workflow" }));
  return user;
}

describe("OpenWorkflowMenu", () => {
  it("does not load workflows until it is opened", async () => {
    render(<OpenWorkflowMenu />);
    expect(listAgents.mock.calls.at(-1)?.[1].query.enabled).toBe(false);

    await userEvent.click(
      screen.getByRole("button", { name: "Open workflow" }),
    );
    await waitFor(() =>
      expect(listAgents.mock.calls.at(-1)?.[1].query.enabled).toBe(true),
    );
  });

  it("lists the user's workflows by name, most recently edited first", async () => {
    await openMenu();

    const popover = await screen.findByTestId("open-workflow-popover");
    expect(within(popover).getByText("Weekly report")).toBeDefined();
    expect(within(popover).getByText("Lead sync")).toBeDefined();
    expect(listAgents.mock.calls.at(-1)?.[0]).toMatchObject({
      sort_by: "updatedAt",
      is_hidden: false,
    });
    expect(listAgents.mock.calls.at(-1)?.[0]).not.toHaveProperty("search_term");
  });

  it("opens the chosen workflow in the builder", async () => {
    const user = await openMenu();

    await user.click(await screen.findByText("Lead sync"));

    expect(push).toHaveBeenCalledWith("/build?flowID=graph-2");
    await waitFor(() =>
      expect(screen.queryByTestId("open-workflow-popover")).toBeNull(),
    );
  });

  it("searches by name once typing pauses", async () => {
    const user = await openMenu();

    await user.type(
      await screen.findByRole("textbox", { name: "Search your workflows" }),
      "lead",
    );

    await waitFor(() =>
      expect(listAgents.mock.calls.at(-1)?.[0]).toMatchObject({
        search_term: "lead",
      }),
    );
  });

  it("says so when nothing matches", async () => {
    listAgents.mockReturnValue(
      result({ data: { pages: [{ status: 200, data: { agents: [] } }] } }),
    );
    await openMenu();

    expect(
      await screen.findByText("You have no saved workflows yet."),
    ).toBeDefined();
  });

  it("offers a retry when the list fails to load", async () => {
    const refetch = vi.fn();
    listAgents.mockReturnValue(
      result({ data: undefined, isError: true, refetch }),
    );
    const user = await openMenu();

    await user.click(await screen.findByRole("button", { name: "Try again" }));
    expect(refetch).toHaveBeenCalled();
  });
});
