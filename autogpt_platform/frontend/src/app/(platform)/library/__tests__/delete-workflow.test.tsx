import { EmptyTasks } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/other/EmptyTasks";
import { AgentActionsDropdown } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/AgentActionsDropdown";
import {
  useGetV2GetLibraryAgent,
  useGetV2ListLibraryAgents,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getPaginatedTotalCount, okData, unpaginate } from "@/app/api/helpers";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, expect, it, vi } from "vitest";
import { AgentCardMenu } from "../components/LibraryAgentCard/components/AgentCardMenu";
import { useFavoriteAgents } from "../hooks/useFavoriteAgents";

const { push } = vi.hoisted(() => ({ push: vi.fn() }));
vi.mock("next/navigation", async (importActual) => ({
  ...(await importActual<typeof import("next/navigation")>()),
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/library",
  useSearchParams: () => new URLSearchParams(),
}));

const DIGEST = workflow("digest", "Morning digest");
const INVOICES = workflow("invoices", "Invoice chaser");

function workflow(id: string, name: string) {
  return getGetV2GetLibraryAgentResponseMock({
    id,
    name,
    graph_id: `graph-${id}`,
    marketplace_listing: null,
  });
}

interface Props {
  Delete: (props: { agent: LibraryAgent }) => React.ReactNode;
}

// The list of a page, the longer one of the Library and the favorites, beside
// what deletes.
function Page({ Delete }: Props) {
  const own = useGetV2GetLibraryAgent(DIGEST.id, { query: { select: okData } });
  const list = useGetV2ListLibraryAgents(undefined, {
    query: { select: okData },
  });
  const pages = useGetV2ListLibraryAgentsInfinite(
    { page: 1 },
    {
      query: {
        getNextPageParam: () => undefined,
        select: (data) => ({
          agents: unpaginate(data, "agents"),
          total: getPaginatedTotalCount(data),
        }),
      },
    },
  );
  const favorites = useFavoriteAgents({
    searchTerm: "",
    organizationId: null,
    teamId: null,
  });
  return (
    <>
      <p>{own.isError ? "Not found" : own.data && "Here"}</p>
      <ul aria-label="Short list">
        {list.data?.agents.map(({ id, name }) => (
          <li key={id}>{name}</li>
        ))}
      </ul>
      <ul aria-label="Long list">
        {pages.data?.agents.map(({ id, name }) => (
          <li key={id}>{name}</li>
        ))}
      </ul>
      <p>{pages.data?.total} in the Library</p>
      <ul aria-label="Favorites">
        {favorites.allAgents.map(({ id, name }) => (
          <li key={id}>{name}</li>
        ))}
      </ul>
      <p>{favorites.agentCount} favorites</p>
      <Delete agent={DIGEST} />
    </>
  );
}

function names(list: string) {
  return within(screen.getByRole("list", { name: list }))
    .queryAllByRole("listitem")
    .map((item) => item.textContent);
}

beforeEach(() => push.mockClear());

it.each([
  ["its card in the Library", AgentCardMenu, true],
  ["the menu of its page", AgentActionsDropdown, true],
  ["its page without tasks", EmptyTasks, false],
])(
  "closes the question once a workflow is deleted from %s, though the lists don't answer",
  async (_, Delete, hasMenu) => {
    let isDeleted = false;
    const askedSince: string[] = [];
    server.use(
      http.get("*/api/library/agents", () =>
        isDeleted
          ? HttpResponse.json({ detail: "Try later" }, { status: 503 })
          : HttpResponse.json({
              agents: [DIGEST, INVOICES],
              pagination: {
                total_items: 2,
                total_pages: 1,
                current_page: 1,
                page_size: 20,
              },
            }),
      ),
      http.get("*/api/library/agents/favorites", () =>
        isDeleted
          ? HttpResponse.json({ detail: "Try later" }, { status: 503 })
          : HttpResponse.json({
              agents: [DIGEST],
              pagination: {
                total_items: 1,
                total_pages: 1,
                current_page: 1,
                page_size: 10,
              },
            }),
      ),
      http.get(`*/api/library/agents/${DIGEST.id}`, ({ request }) => {
        if (!isDeleted) return HttpResponse.json(DIGEST);
        askedSince.push(request.url);
        return HttpResponse.json({ detail: "Not found" }, { status: 404 });
      }),
      http.delete(`*/api/library/agents/${DIGEST.id}`, () => {
        isDeleted = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    // With the app's own retries, as in the browser.
    render(<Page Delete={Delete} />, { queryClient: new QueryClient() });
    await waitFor(() => {
      expect(names("Short list")).toEqual([DIGEST.name, INVOICES.name]);
      expect(names("Long list")).toEqual([DIGEST.name, INVOICES.name]);
      expect(names("Favorites")).toEqual([DIGEST.name]);
    });
    expect(await screen.findByText("Here")).toBeDefined();

    if (hasMenu) {
      await userEvent.click(
        screen.getByRole("button", { name: "More actions" }),
      );
      await userEvent.click(
        await screen.findByRole("menuitem", { name: "Delete workflow" }),
      );
    } else {
      await userEvent.click(
        screen.getByRole("button", { name: "Delete workflow" }),
      );
    }
    const question = await screen.findByRole("dialog");
    await userEvent.click(
      within(question).getByRole("button", { name: /^Delete workflow$/i }),
    );

    await waitFor(() => expect(push).toHaveBeenCalledWith("/library"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(names("Short list")).toEqual([INVOICES.name]);
    expect(names("Long list")).toEqual([INVOICES.name]);
    expect(screen.getByText("1 in the Library")).toBeDefined();
    expect(names("Favorites")).toEqual([]);
    expect(screen.getByText("0 favorites")).toBeDefined();
    // Its page stands until the Library opens.
    expect(screen.getByText("Here")).toBeDefined();
    expect(askedSince).toEqual([]);
  },
);
