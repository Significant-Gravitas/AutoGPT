import { server } from "@/mocks/mock-server";
import { getGetV2ListGrantsSharedWithMyTeamsQueryKey } from "@/app/api/__generated__/endpoints/grants/grants";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SharedWithTeamsSection } from "./SharedWithTeamsSection";

const TEAM_A = {
  id: "team-a",
  name: "Growth",
  slug: "growth",
  isDefault: false,
  joinPolicy: "closed",
  orgId: "org-1",
};

const GENERAL = {
  ...TEAM_A,
  id: "team-general",
  name: "General",
  slug: "general",
  isDefault: true,
};

const RECEIVED_URL =
  "http://localhost:3000/api/proxy/api/orgs/org-1/grants/received";

const RECEIVED_GRANT = {
  id: "grant-1",
  agent_graph_id: "graph-9",
  agent_graph_version: 2,
  follow_latest: true,
  principal_id: "team-a",
  capability: "EXECUTE",
  credential_mode: "CONSUMER",
  graph_name: "Ops Copilot",
  graph_description: "Automates the ops runbook.",
  created_at: new Date("2026-07-01T00:00:00Z").toISOString(),
};

const TEAM_ORG = {
  id: "org-1",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 3,
};

function seedTeams(teams: (typeof TEAM_A)[], org = TEAM_ORG) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [org],
    teams,
    isLoaded: true,
  });
}

function answerWith(grants: object[]) {
  server.use(http.get(RECEIVED_URL, () => HttpResponse.json(grants)));
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedTeams([TEAM_A]);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.useRealTimers();
});

describe("SharedWithTeamsSection", () => {
  it("does not fetch received grants for an account with teams when disabled", () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    const queryClient = new QueryClient();
    render(
      <QueryClientProvider client={queryClient}>
        <SharedWithTeamsSection />
      </QueryClientProvider>,
    );

    expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
    expect(
      queryClient.getQueryState(
        getGetV2ListGrantsSharedWithMyTeamsQueryKey("org-1"),
      )?.fetchStatus,
    ).toBe("idle");
  });

  it("hides already loaded shared workflows when the flag turns off", async () => {
    answerWith([RECEIVED_GRANT]);
    const view = render(<SharedWithTeamsSection />);
    await screen.findByText("Ops Copilot");

    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    view.rerender(<SharedWithTeamsSection />);

    expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
    expect(screen.queryByText("Ops Copilot")).toBeNull();
  });

  it("says which team got each workflow, what it may do and since when", async () => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(2026, 11, 29, 12) });
    seedTeams([GENERAL, TEAM_A]);
    answerWith([
      {
        ...RECEIVED_GRANT,
        created_at: new Date(2026, 11, 29, 9).toISOString(),
      },
      {
        ...RECEIVED_GRANT,
        id: "grant-2",
        graph_name: "Weekly pipeline summary",
        capability: "VIEW",
        created_at: new Date(2026, 11, 28, 23).toISOString(),
      },
      {
        ...RECEIVED_GRANT,
        id: "grant-3",
        graph_name: "Lead enrichment",
        principal_id: "team-general",
        created_at: new Date(2026, 11, 11, 9).toISOString(),
      },
      {
        ...RECEIVED_GRANT,
        id: "grant-4",
        graph_name: "Expense checker",
        created_at: new Date(2025, 10, 27, 9).toISOString(),
      },
    ]);

    render(<SharedWithTeamsSection />);

    expect(
      await screen.findByRole("heading", { name: "Shared with your teams" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Other teams' workflows your teams can use. They run with your own connections, your team's or Acme's.",
      ),
    ).toBeDefined();
    const rows = screen
      .getAllByRole("listitem")
      .map((row) => row.textContent ?? "");
    expect(rows).toHaveLength(4);
    expect(rows[0]).toContain("Ops Copilot");
    expect(rows[0]).toContain("Automates the ops runbook.");
    expect(screen.getAllByTitle("Automates the ops runbook.")).not.toHaveLength(
      0,
    );
    expect(rows[0]).toContain("Growth can run it · shared today");
    expect(rows[1]).toContain("Growth can view it · shared yesterday");
    expect(rows[2]).toContain("General can run it · shared Dec 11");
    expect(rows[3]).toContain("Growth can run it · shared Nov 27, 2025");
  });

  it("says who shared it, by first name, or in full when two share one", async () => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(2026, 11, 29, 12) });
    const shared_on = new Date(2026, 11, 11, 9).toISOString();
    answerWith(
      [
        { shared_by_name: "Nicholas" },
        { shared_by_name: "Elena Petrova", capability: "VIEW" },
        { shared_by_name: "Lee Chen" },
        { shared_by_name: "Lee Brown" },
        { shared_by_name: null },
        { shared_by_name: "sam@acme.com" },
      ].map((more, i) => ({
        ...RECEIVED_GRANT,
        created_at: shared_on,
        id: `grant-${i}`,
        graph_name: `Workflow ${i}`,
        ...more,
      })),
    );
    render(<SharedWithTeamsSection />);

    await screen.findByText("Workflow 0");
    const lines = screen
      .getAllByRole("listitem")
      .map((row) => row.textContent?.match(/Growth can .*$/)?.[0]);
    expect(lines).toEqual([
      "Growth can run it · from Nicholas, Dec 11",
      "Growth can view it · from Elena, Dec 11",
      "Growth can run it · from Lee Chen, Dec 11",
      "Growth can run it · from Lee Brown, Dec 11",
      "Growth can run it · shared Dec 11",
      "Growth can run it · from sam@acme.com, Dec 11",
    ]);
  });

  it("leaves out what a team the person is in shared with another of theirs", async () => {
    seedTeams([GENERAL, TEAM_A]);
    answerWith([
      {
        ...RECEIVED_GRANT,
        graph_name: "From my own team",
        from_team_id: GENERAL.id,
        from_team_name: "General",
      },
      {
        ...RECEIVED_GRANT,
        id: "grant-2",
        graph_name: "From another team",
        from_team_id: "team-platform",
        from_team_name: "Platform",
      },
      {
        ...RECEIVED_GRANT,
        id: "grant-3",
        graph_name: "From a team it doesn't name",
        from_team_id: null,
      },
    ]);
    render(<SharedWithTeamsSection />);

    await screen.findByText("From another team");
    expect(screen.getByText("From a team it doesn't name")).toBeDefined();
    expect(screen.queryByText("From my own team")).toBeNull();
    expect(
      screen.getByRole("region", { name: "Shared with your teams" })
        .textContent,
    ).toContain("Shared with your teams2");
  });

  it.each([
    ["beside one that does", [RECEIVED_GRANT]],
    ["and shows nothing when there is no other", []],
  ])(
    "leaves out a share that opens nothing any more, %s",
    async (_, others) => {
      const gone = {
        ...RECEIVED_GRANT,
        id: "grant-gone",
        graph_name: null,
        graph_description: null,
        shared_by_name: "Nicholas",
      };
      answerWith([gone, ...others]);
      const queryClient = new QueryClient();
      render(<SharedWithTeamsSection />, { queryClient });

      await waitFor(() =>
        expect(
          queryClient.getQueryState(
            getGetV2ListGrantsSharedWithMyTeamsQueryKey("org-1"),
          )?.status,
        ).toBe("success"),
      );
      if (others.length === 0) {
        expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
        return;
      }
      await screen.findByText("Ops Copilot");
      expect(screen.getAllByRole("listitem")).toHaveLength(1);
      expect(screen.queryByText("Shared workflow")).toBeNull();
      expect(
        screen.getByRole("region", { name: "Shared with your teams" })
          .textContent,
      ).toContain("Shared with your teams1");
    },
  );

  it("keeps a workflow with an empty name, which opens like any other", async () => {
    answerWith([{ ...RECEIVED_GRANT, graph_name: "" }]);
    render(<SharedWithTeamsSection />);

    expect(await screen.findByText("Shared workflow")).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Run Shared workflow" }),
    ).toBeDefined();
  });

  it("keeps the names apart from the words around them, whatever way they read", async () => {
    seedTeams([{ ...TEAM_A, name: "עיצוב" }]);
    answerWith([{ ...RECEIVED_GRANT, shared_by_name: "נועה" }]);
    render(<SharedWithTeamsSection />);

    const row = await screen.findByRole("listitem");
    expect(
      [...row.querySelectorAll("bdi")].map((name) => name.textContent),
    ).toEqual(["Ops Copilot", "עיצוב", "נועה"]);
  });

  it("offers no Run for one that starts by itself, and says so", async () => {
    answerWith([{ ...RECEIVED_GRANT, has_external_trigger: true }]);
    render(<SharedWithTeamsSection />);

    expect(await screen.findByText(/ · starts by itself$/)).toBeDefined();
    expect(screen.queryByRole("link", { name: /^Run/ })).toBeNull();
    expect(
      screen.getByRole("link", { name: "Look inside Ops Copilot" }),
    ).toBeDefined();
  });

  it("offers Run only where the team may run it", async () => {
    answerWith([
      RECEIVED_GRANT,
      {
        ...RECEIVED_GRANT,
        id: "grant-2",
        graph_name: "Weekly pipeline summary",
        capability: "VIEW",
      },
    ]);

    render(<SharedWithTeamsSection />);

    await screen.findByText("Ops Copilot");
    expect(screen.getAllByRole("link", { name: /^Run / })).toHaveLength(1);
    expect(screen.getByRole("link", { name: "Run Ops Copilot" })).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Look inside Weekly pipeline summary" }),
    ).toBeDefined();
  });

  it("opens the version the team keeps, or the newest when it gets every change", async () => {
    answerWith([
      RECEIVED_GRANT,
      {
        ...RECEIVED_GRANT,
        id: "grant-2",
        agent_graph_id: "graph-10",
        follow_latest: false,
        graph_name: "Pinned Runbook",
      },
    ]);

    render(<SharedWithTeamsSection />);

    const newest = await screen.findByRole("link", { name: "Run Ops Copilot" });
    const kept = screen.getByRole("link", { name: "Run Pinned Runbook" });
    expect(newest.getAttribute("href")).toContain("flowID=graph-9");
    expect(newest.getAttribute("href")).not.toContain("flowVersion");
    expect(newest.getAttribute("href")).toContain("teamId=team-a");
    expect(kept.getAttribute("href")).toContain("flowID=graph-10");
    expect(kept.getAttribute("href")).toContain("flowVersion=2");
  });

  it("opens ready to run from Run, and only opens from Look inside", async () => {
    answerWith([RECEIVED_GRANT]);
    render(<SharedWithTeamsSection />);

    const run = await screen.findByRole("link", { name: "Run Ops Copilot" });
    expect(run.getAttribute("href")).toContain("run=true");
    for (const look of screen.getAllByRole("link", {
      name: "Look inside Ops Copilot",
    }))
      expect(look.getAttribute("href")).not.toContain("run=");
  });

  it.each([
    [6, 6],
    [7, 6],
  ])("of %i workflows shows %i at first", async (count, shown) => {
    answerWith(
      Array.from({ length: count }, (_, i) => ({
        ...RECEIVED_GRANT,
        id: `grant-${i}`,
        graph_name: `Workflow ${i}`,
      })),
    );

    render(<SharedWithTeamsSection />);

    await screen.findByText("Workflow 0");
    expect(screen.getAllByRole("listitem")).toHaveLength(shown);
    if (count === shown) {
      expect(screen.queryByRole("button", { name: /^Show all/ })).toBeNull();
      return;
    }
    fireEvent.click(screen.getByRole("button", { name: `Show all ${count}` }));
    expect(screen.getAllByRole("listitem")).toHaveLength(count);
    expect(screen.queryByRole("button", { name: /^Show all/ })).toBeNull();
  });

  it("says when it couldn't load, rather than looking as if nothing is shared", async () => {
    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 500 })),
    );
    render(<SharedWithTeamsSection />);

    expect(
      await screen.findByText(
        "We couldn't load what was shared with your teams.",
      ),
    ).toBeDefined();

    answerWith([RECEIVED_GRANT]);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByText("Ops Copilot")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps the message and Try again on the page while it asks again", async () => {
    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 500 })),
    );
    render(<SharedWithTeamsSection />);
    const retry = await screen.findByRole("button", { name: "Try again" });

    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.get(RECEIVED_URL, async () => {
        await held;
        return HttpResponse.json([RECEIVED_GRANT]);
      }),
    );
    try {
      fireEvent.click(retry);
      await waitFor(() =>
        expect(
          screen.getByRole("button", { name: "Try again" }),
        ).toHaveProperty("disabled", true),
      );
      expect(
        screen.getByText("We couldn't load what was shared with your teams."),
      ).toBeDefined();
    } finally {
      answer();
    }
    expect(await screen.findByText("Ops Copilot")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("takes loaded workflows off the page once the server refuses the person", async () => {
    answerWith([RECEIVED_GRANT]);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(<SharedWithTeamsSection />, { queryClient });
    await screen.findByText("Ops Copilot");

    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 403 })),
    );
    await act(() => queryClient.invalidateQueries());

    await waitFor(() =>
      expect(screen.queryByTestId("shared-with-teams-section")).toBeNull(),
    );
    expect(screen.queryByText("Ops Copilot")).toBeNull();
    expect(screen.queryByRole("link", { name: /^Run/ })).toBeNull();
  });

  it.each([
    ["while the page stays open", false],
    ["on coming back to the page", true],
  ])(
    "doesn't bring them back when a refresh after the refusal only fails, %s",
    async (_when, comesBack) => {
      answerWith([RECEIVED_GRANT]);
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      const view = render(<SharedWithTeamsSection />, { queryClient });
      await screen.findByText("Ops Copilot");

      server.use(
        http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 403 })),
      );
      await act(() => queryClient.invalidateQueries());
      await waitFor(() =>
        expect(screen.queryByTestId("shared-with-teams-section")).toBeNull(),
      );

      server.use(
        http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 500 })),
      );
      if (comesBack) {
        view.unmount();
        render(<SharedWithTeamsSection />, { queryClient });
      } else {
        await act(() => queryClient.invalidateQueries());
      }
      const retry = await screen.findByRole("button", { name: "Try again" });
      expect(screen.queryByText("Ops Copilot")).toBeNull();

      answerWith([RECEIVED_GRANT]);
      fireEvent.click(retry);
      expect(await screen.findByText("Ops Copilot")).toBeDefined();
    },
  );

  it("keeps loaded workflows when a later refresh only fails", async () => {
    answerWith([RECEIVED_GRANT]);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(<SharedWithTeamsSection />, { queryClient });
    await screen.findByText("Ops Copilot");

    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 500 })),
    );
    await act(() => queryClient.invalidateQueries());

    expect(screen.getByText("Ops Copilot")).toBeDefined();
  });

  it("shows nothing, and no Try again, to someone the server refuses", async () => {
    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 403 })),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(<SharedWithTeamsSection />, { queryClient });

    await waitFor(() =>
      expect(
        queryClient.getQueryState(
          getGetV2ListGrantsSharedWithMyTeamsQueryKey("org-1"),
        )?.status,
      ).toBe("error"),
    );
    expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("renders nothing (and makes no request) in a personal workspace", () => {
    const requested = vi.fn();
    server.use(
      http.get(RECEIVED_URL, () => {
        requested();
        return HttpResponse.json([RECEIVED_GRANT], { status: 200 });
      }),
    );
    seedTeams([TEAM_A], { ...TEAM_ORG, isPersonal: true });
    const queryClient = new QueryClient();

    render(<SharedWithTeamsSection />, { queryClient });

    // An enabled query starts fetching as it mounts; this one stays idle.
    const queryKey = getGetV2ListGrantsSharedWithMyTeamsQueryKey("org-1");
    expect(queryClient.isFetching({ queryKey })).toBe(0);
    expect(queryClient.getQueryState(queryKey)?.fetchStatus ?? "idle").toBe(
      "idle",
    );
    expect(requested).not.toHaveBeenCalled();
    expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
  });

  it("renders nothing (and makes no request) for solo users with no teams", () => {
    // No server.use handler: if a request fired, onUnhandledRequest:"error"
    // would fail the test, proving the query stays disabled for solo users.
    seedTeams([]);

    render(<SharedWithTeamsSection />);

    expect(screen.queryByTestId("shared-with-teams-section")).toBeNull();
  });

  it("renders nothing when no workflows are shared with the teams", async () => {
    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json([], { status: 200 })),
    );

    render(<SharedWithTeamsSection />);

    await waitFor(() =>
      expect(screen.queryByTestId("shared-with-teams-section")).toBeNull(),
    );
  });
});
