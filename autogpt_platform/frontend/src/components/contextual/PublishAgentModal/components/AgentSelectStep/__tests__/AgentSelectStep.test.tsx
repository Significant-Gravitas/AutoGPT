import { useOrgTeamStore } from "@/services/org-team/store";
import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { render } from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import {
  getGetV2ListUserOrganizationsMockHandler,
  getGetV2ListUserOrganizationsMockHandler401,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true }),
}));

import { AgentSelectStep } from "../AgentSelectStep";

function fakeAgents(total: number, page: number, pageSize: number) {
  const start = (page - 1) * pageSize;
  return Array.from({ length: Math.min(pageSize, total - start) }, (_, i) => {
    const idx = start + i + 1;
    return {
      graph_id: `graph-${idx}`,
      graph_version: 1,
      agent_name: `Agent ${idx}`,
      description: `Description ${idx}`,
      last_edited: new Date(
        `2026-05-${String(((idx - 1) % 28) + 1).padStart(2, "0")}T00:00:00Z`,
      ).toISOString(),
      agent_image: null,
      recommended_schedule_cron: null,
    };
  });
}

function installHandler(total = 47, pageSize = 10) {
  server.use(
    http.get(
      "http://localhost:3000/api/proxy/api/store/my-unpublished-agents",
      ({ request }) => {
        const url = new URL(request.url);
        const page = Number(url.searchParams.get("page") ?? "1");
        const size = Number(url.searchParams.get("page_size") ?? pageSize);
        return HttpResponse.json({
          agents: fakeAgents(total, page, size),
          pagination: {
            current_page: page,
            total_items: total,
            total_pages: Math.ceil(total / size),
            page_size: size,
          },
        });
      },
    ),
  );
}

function installSearchHandler() {
  const observedSearchQueries: string[] = [];

  server.use(
    http.get(
      "http://localhost:3000/api/proxy/api/store/my-unpublished-agents",
      ({ request }) => {
        const url = new URL(request.url);
        const searchQuery = url.searchParams.get("search_query") ?? "";
        observedSearchQueries.push(searchQuery);

        const agents =
          searchQuery.toLowerCase() === "invoice"
            ? [
                {
                  graph_id: "graph-invoice",
                  graph_version: 1,
                  agent_name: "Invoice Agent",
                  description: "Processes invoices",
                  last_edited: "2026-05-01T00:00:00.000Z",
                  agent_image: null,
                  recommended_schedule_cron: null,
                },
              ]
            : searchQuery
              ? []
              : fakeAgents(3, 1, 10);

        return HttpResponse.json({
          agents,
          pagination: {
            current_page: 1,
            total_items: agents.length,
            total_pages: agents.length > 0 ? 1 : 0,
            page_size: 10,
          },
        });
      },
    ),
  );

  return observedSearchQueries;
}

describe("AgentSelectStep", () => {
  const onSelect = vi.fn();
  const onCancel = vi.fn();
  const onNext = vi.fn();
  const onOpenBuilder = vi.fn();

  beforeEach(() => {
    onSelect.mockReset();
    onCancel.mockReset();
    onNext.mockReset();
    onOpenBuilder.mockReset();
  });

  it("renders the loaded agents and a pagination bar when totalPages > 1", async () => {
    installHandler(47, 10);
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    expect(
      await screen.findByText("Agent 1", {}, { timeout: 3000 }),
    ).toBeDefined();
    expect(screen.getByText("Agent 10")).toBeDefined();
    expect(screen.getByText("1–10 of 47")).toBeDefined();
    expect(screen.getByRole("button", { name: "Next page" })).toBeDefined();
  });

  it("selecting an agent enables Continue and forwards data via onNext", async () => {
    installHandler(12, 10);
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    const card = await screen.findByText("Agent 1", {}, { timeout: 3000 });
    fireEvent.click(card);
    expect(onSelect).toHaveBeenCalledWith("graph-1", 1);

    const continueBtn = screen.getByRole("button", { name: "Continue" });
    await waitFor(() =>
      expect(continueBtn).not.toHaveProperty("disabled", true),
    );

    fireEvent.click(continueBtn);
    expect(onNext).toHaveBeenCalledWith(
      "graph-1",
      1,
      expect.objectContaining({ name: "Agent 1" }),
      null,
      null,
    );
  });

  it("clicking the Next page button advances to page 2", async () => {
    installHandler(47, 10);
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    await screen.findByText("Agent 1", {}, { timeout: 3000 });

    fireEvent.click(screen.getByRole("button", { name: "Next page" }));

    await waitFor(
      () => {
        expect(screen.queryByText("11–20 of 47")).not.toBeNull();
      },
      { timeout: 3000 },
    );
  });

  it("shows the empty state when the user has no agents", async () => {
    server.use(
      http.get(
        "http://localhost:3000/api/proxy/api/store/my-unpublished-agents",
        () =>
          HttpResponse.json({
            agents: [],
            pagination: {
              current_page: 1,
              total_items: 0,
              total_pages: 0,
              page_size: 10,
            },
          }),
      ),
    );

    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    expect(
      await screen.findByText(
        "No publishable workflows yet",
        {},
        { timeout: 3000 },
      ),
    ).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Open builder" }));
    expect(onOpenBuilder).toHaveBeenCalled();
  });

  describe("with nothing to submit", () => {
    const ACME = {
      id: "org-acme",
      name: "Acme",
      slug: "acme",
      avatarUrl: null,
      isPersonal: false,
      memberCount: 12,
    };
    const ACME_ANSWER: OrgResponse = {
      id: ACME.id,
      name: ACME.name,
      slug: ACME.slug,
      avatar_url: null,
      description: null,
      is_personal: false,
      member_count: ACME.memberCount,
      created_at: new Date("2026-05-01T00:00:00Z"),
    };
    const LEES = { ...ACME, id: "org-lee", name: "Lee", isPersonal: true };
    const FAILED = "We could not load your workflows";
    const OWN_BOX = "No publishable workflows yet";
    const ACME_BOX = "Nothing to submit from Acme";

    function open() {
      installHandler(0);
      render(
        <AgentSelectStep
          onSelect={onSelect}
          onCancel={onCancel}
          onNext={onNext}
          onOpenBuilder={onOpenBuilder}
        />,
      );
    }

    // Until the empty list has arrived and been drawn, neither box could show.
    async function openUntilAnswered() {
      const answered = vi.fn();
      function onAnswer({ request }: { request: Request }) {
        if (request.url.includes("my-unpublished-agents")) answered();
      }
      server.events.on("response:mocked", onAnswer);
      onTestFinished(() => {
        server.events.removeListener("response:mocked", onAnswer);
      });
      open();
      await waitFor(() => expect(answered).toHaveBeenCalled());
      await waitFor(() =>
        expect(
          screen
            .getByRole("region", { name: "Scrollable list of workflows" })
            .getAttribute("aria-busy"),
        ).toBe("false"),
      );
    }

    function expectNeitherBox() {
      expect(screen.queryByText(OWN_BOX)).toBeNull();
      expect(screen.queryByText(/Nothing to submit from/)).toBeNull();
    }

    afterEach(() =>
      useOrgTeamStore.setState(useOrgTeamStore.getInitialState()),
    );

    it("says in an organization whose workflows can be submitted", async () => {
      useOrgTeamStore.setState({
        activeOrgID: ACME.id,
        orgs: [ACME],
        isLoaded: true,
      });
      open();

      expect(await screen.findByText(ACME_BOX)).toBeDefined();
      expect(
        screen.getByText(
          "Only a workflow of your own can be submitted to the Marketplace. The ones made in Acme belong to its teams. To submit one of yours, switch to your personal account.",
        ),
      ).toBeDefined();
      expect(screen.queryByText(OWN_BOX)).toBeNull();
      expect(screen.queryByRole("button", { name: "Open builder" })).toBeNull();
    });

    it("leads to the builder in a personal account", async () => {
      useOrgTeamStore.setState({
        activeOrgID: LEES.id,
        orgs: [LEES],
        personalOrgID: LEES.id,
        isLoaded: true,
      });
      open();

      expect(await screen.findByText(OWN_BOX)).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Open builder" }),
      ).toBeDefined();
      expect(screen.queryByText(/Nothing to submit from/)).toBeNull();
    });

    it("says neither until the organization is known", async () => {
      useOrgTeamStore.setState({
        activeOrgID: ACME.id,
        orgs: [],
        isLoaded: false,
        isOrgOpen: true,
      });
      await openUntilAnswered();
      expectNeitherBox();

      act(() => useOrgTeamStore.setState({ orgs: [ACME], isLoaded: true }));
      expect(await screen.findByText(ACME_BOX)).toBeDefined();
    });

    it("asks for the list again when it lacks the organization just joined", async () => {
      useOrgTeamStore.setState({
        activeOrgID: ACME.id,
        orgs: [LEES],
        personalOrgID: LEES.id,
        isLoaded: true,
      });
      let answerList = () => {};
      const held = new Promise<void>((resolve) => (answerList = resolve));
      onTestFinished(() => answerList());
      server.use(
        getGetV2ListUserOrganizationsMockHandler(async () => {
          await held;
          return [ACME_ANSWER];
        }),
      );
      await openUntilAnswered();
      expectNeitherBox();

      answerList();
      expect(await screen.findByText(ACME_BOX)).toBeDefined();
      expect(screen.queryByText(OWN_BOX)).toBeNull();
    });

    it.each([
      ["fails", getGetV2ListUserOrganizationsMockHandler401()],
      ["lacks it again", getGetV2ListUserOrganizationsMockHandler([])],
    ])("offers a retry when that list %s", async (_, answer) => {
      useOrgTeamStore.setState({
        activeOrgID: ACME.id,
        orgs: [LEES],
        personalOrgID: LEES.id,
        isLoaded: true,
      });
      server.use(answer);
      open();

      expect(await screen.findByText(FAILED)).toBeDefined();
      expect(screen.getByRole("button", { name: "Retry" })).toBeDefined();
      expectNeitherBox();
    });

    it("asks whose a personal one is, and says neither until then", async () => {
      useOrgTeamStore.setState({
        activeOrgID: LEES.id,
        orgs: [LEES, ACME],
        isLoaded: true,
      });
      await openUntilAnswered();
      expectNeitherBox();
      expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);

      act(() => useOrgTeamStore.getState().stopAwaitingPersonalOrg());
      expect(await screen.findByText(FAILED)).toBeDefined();

      act(() => useOrgTeamStore.getState().setPersonalOrgID(LEES.id));
      expect(await screen.findByText(OWN_BOX)).toBeDefined();
    });

    it("doesn't take somebody else's personal one for the person's own", async () => {
      useOrgTeamStore.setState({
        activeOrgID: LEES.id,
        orgs: [LEES],
        personalOrgID: "org-nina",
        isLoaded: true,
      });
      open();

      expect(
        await screen.findByText("Nothing to submit from Lee"),
      ).toBeDefined();
      expect(screen.queryByText(OWN_BOX)).toBeNull();
    });
  });

  it("passes the debounced search query to the unpublished agents request", async () => {
    const observedSearchQueries = installSearchHandler();
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    await screen.findByText("Agent 1", {}, { timeout: 3000 });

    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search your workflows" }),
      { target: { value: "invoice" } },
    );

    await waitFor(
      () => {
        expect(observedSearchQueries).toContain("invoice");
        expect(screen.queryByText("Invoice Agent")).not.toBeNull();
      },
      { timeout: 3000 },
    );
  });

  it("shows a searchable no-matches state that can clear the query", async () => {
    installSearchHandler();
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    await screen.findByText("Agent 1", {}, { timeout: 3000 });

    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search your workflows" }),
      { target: { value: "unknown" } },
    );

    expect(
      await screen.findByTestId(
        "agent-search-no-matches",
        {},
        { timeout: 3000 },
      ),
    ).toBeDefined();

    fireEvent.click(
      screen.getAllByRole("button", { name: "Clear search" }).at(-1)!,
    );

    await waitFor(
      () => {
        expect(screen.queryByText("Agent 1")).not.toBeNull();
      },
      { timeout: 3000 },
    );
  });

  it("renders the ellipsis page range when total pages exceeds 7", async () => {
    // 100 items / 10 per page = 10 pages → ellipsis branch is exercised.
    installHandler(100, 10);
    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    await screen.findByText("Agent 1", {}, { timeout: 3000 });

    // The ellipsis character should show up between page chunks.
    expect(screen.getAllByText("…").length).toBeGreaterThan(0);

    // First and last pages are always shown.
    expect(
      screen.getByRole("button", { name: "1", current: "page" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "10" })).toBeDefined();

    // Clicking a numeric page button jumps to that page.
    fireEvent.click(screen.getByRole("button", { name: "10" }));
    await waitFor(
      () => {
        expect(screen.queryByText("91–100 of 100")).not.toBeNull();
      },
      { timeout: 3000 },
    );
  });

  it("renders the error state when the API fails", async () => {
    server.use(
      http.get(
        "http://localhost:3000/api/proxy/api/store/my-unpublished-agents",
        () => HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );

    render(
      <AgentSelectStep
        onSelect={onSelect}
        onCancel={onCancel}
        onNext={onNext}
        onOpenBuilder={onOpenBuilder}
      />,
    );

    expect(
      await screen.findByText(
        "We could not load your workflows",
        {},
        { timeout: 3000 },
      ),
    ).toBeDefined();
  });
});
