import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { getListExpertsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import {
  getGetV2GetLibraryAgentsByIdsMockHandler200,
  getGetV2ListLibraryAgentsMockHandler200,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getListCopilotSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { LibraryAgentResponse } from "@/app/api/__generated__/models/libraryAgentResponse";
import { Expert } from "@/app/api/__generated__/models/expert";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import AutopilotPage from "../page";

const { notFoundMock } = vi.hoisted(() => ({ notFoundMock: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/experts/autopilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
  notFound: () => {
    notFoundMock();
    throw new Error("NEXT_NOT_FOUND");
  },
}));

function makeExpert(over: Partial<Expert> = {}): Expert {
  return {
    id: "expert-maria",
    name: "Maria",
    avatar_url: null,
    role: "Marketing Strategist",
    bio: null,
    skills: [],
    tagline: null,
    identity: "You are Maria.",
    voice_preferences: null,
    boundaries: null,
    protected_soul_rules: [],
    is_template: false,
    source_template_id: "template-maria",
    is_archived: false,
    workflows: [],
    ...over,
  } as Expert;
}

const maria = makeExpert({
  skills: ["Copywriting", "SEO"],
  workflows: [
    {
      id: "wf-1",
      store_listing_version_id: "slv-1",
      library_agent_id: "lib-1",
      graph_id: "graph-1",
      name: "Content Calendar",
      description: "Plans a week of posts",
      schedule_cron: "40 7 * * *",
      schedule_id: "sched-1",
    },
    {
      id: "wf-2",
      store_listing_version_id: "slv-2",
      library_agent_id: "lib-2",
      graph_id: "graph-2",
      name: "SEO Audit",
      description: null,
      schedule_cron: "0 9 * * 1",
      schedule_id: null,
    },
  ],
});

const lee = makeExpert({
  id: "expert-lee",
  name: "Lee",
  role: "Researcher",
  skills: ["Copywriting", "Analytics"],
});

const firedSam = makeExpert({
  id: "expert-sam",
  name: "Sam",
  role: "Fired",
  is_archived: true,
  skills: ["Ghostwriting"],
});

const mariaSchedule: GraphExecutionJobInfo = {
  id: "sched-1",
  name: "Content Calendar",
  agent_name: "Content Calendar",
  user_id: "user-1",
  graph_id: "graph-1",
  graph_version: 1,
  cron: "40 7 * * *",
  input_data: {},
  next_run_time: new Date(Date.now() + 60 * 60 * 1000).toISOString(),
  expert_id: "expert-maria",
};

/** A schedule nobody on the team owns, which Otto must not claim. */
const straySchedule: GraphExecutionJobInfo = {
  ...mariaSchedule,
  id: "sched-stray",
  name: "Nobody's Job",
  agent_name: "Nobody's Job",
  graph_id: "graph-stray",
  expert_id: null,
};

function makeLibraryAgent(over: Partial<LibraryAgent>): LibraryAgent {
  return {
    id: "lib-free",
    graph_id: "graph-free",
    graph_version: 1,
    name: "Inbox Triage",
    description: "Sorts the morning mail",
    creator_name: "You",
    image_url: null,
    marketplace_listing: null,
    execution_count: 3,
    ...over,
  } as unknown as LibraryAgent;
}

/** Maria owns this one, so it is hers and not Otto's. */
const mariasAgent = makeLibraryAgent({
  id: "lib-1",
  graph_id: "graph-1",
  name: "Content Calendar",
});

const freeAgent = makeLibraryAgent({});

const strayAgent = makeLibraryAgent({
  id: "lib-stray",
  graph_id: "graph-stray",
  name: "Nobody's Job",
  description: "",
});

function libraryResponse(agents: LibraryAgent[]): LibraryAgentResponse {
  return {
    agents,
    pagination: {
      total_items: agents.length,
      total_pages: 1,
      current_page: 1,
      page_size: 100,
    },
  } as LibraryAgentResponse;
}

const librarySkills = [
  { name: "SEO", description: "Rank pages", triggers: [] },
  { name: "Research", description: "Dig up sources", triggers: ["find"] },
  { name: "Analytics", description: "Read the numbers", triggers: [] },
  { name: "Bookkeeping", description: "Balance the books", triggers: [] },
];

beforeEach(() => {
  server.use(
    getListExpertsMockHandler([maria, lee, firedSam]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([
      mariaSchedule,
      straySchedule,
    ]),
    getGetV2ListLibraryAgentsMockHandler200(
      libraryResponse([mariasAgent, freeAgent, strayAgent]),
    ),
    getGetV2GetLibraryAgentsByIdsMockHandler200([freeAgent, strayAgent]),
    getListCopilotSkillsMockHandler200(librarySkills),
  );
});

afterEach(() => {
  notFoundMock.mockReset();
  leaveCompany();
});

async function openTab(name: string) {
  await userEvent.click(await screen.findByRole("tab", { name }));
}

describe("AutopilotPage", () => {
  test("speaks of experts, not of a team, inside a company", async () => {
    openCompany();
    render(<AutopilotPage />);

    expect(await screen.findByText("Built in, always with you.")).toBeDefined();
    expect(
      screen.getByText(
        "Your built-in generalist. It answers questions, runs workflows, and hands work to your experts.",
      ),
    ).toBeDefined();
  });

  test("renders the Otto profile with a chat link and a way back", async () => {
    render(<AutopilotPage />);

    expect(await screen.findByRole("heading", { name: "Otto" })).toBeDefined();
    expect(screen.getByText("Head of AI")).toBeDefined();
    expect(screen.getByText("Built in")).toBeDefined();
    expect(screen.getByText("Identity")).toBeDefined();
    expect(screen.getByText("Works with")).toBeDefined();
    expect(screen.getByText("Boundaries")).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Chat" }).getAttribute("href"),
    ).toBe("/copilot");
    expect(
      screen.getByRole("link", { name: "Back to Team" }).getAttribute("href"),
    ).toBe("/experts");
  });

  test("lists the team's schedules", async () => {
    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });

    await openTab("Schedules");

    const list = screen.getByRole("list", { name: "Expert schedules" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    expect(within(list).getByText("Content Calendar")).toBeDefined();
    expect(within(list).queryByText("Nobody's Job")).toBeNull();
  });

  test("lists the library workflows no expert owns as Otto's", async () => {
    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });

    await openTab("Workflows");

    expect(screen.getByText("Otto's Workflows")).toBeDefined();
    const rows = await screen.findAllByTestId("expert-workflow-row");
    expect(
      rows.map((row) => within(row).getByText(/Job|Triage/).textContent),
    ).toEqual(["Inbox Triage", "Nobody's Job"]);
    // The stray schedule's graph gives its workflow a cadence.
    expect(within(rows[1]).getByText(/Every day at 07:40/)).toBeDefined();
    // Maria's Content Calendar is hers, not Otto's.
    expect(screen.queryByText("Content Calendar")).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Install workflow" }),
    ).toBeNull();
    expect(
      within(rows[0])
        .getByRole("link", { name: "Ask about this workflow" })
        .getAttribute("href"),
    ).toContain("/home#prompt=");
  });

  test("keeps loading library pages so a second-page workflow still counts as Otto's", async () => {
    const pagesRequested: string[] = [];
    server.use(
      getGetV2ListLibraryAgentsMockHandler200(({ request }) => {
        const page = new URL(request.url).searchParams.get("page") ?? "1";
        pagesRequested.push(page);
        const agents = page === "2" ? [strayAgent] : [mariasAgent, freeAgent];
        return {
          ...libraryResponse(agents),
          pagination: {
            total_items: 3,
            total_pages: 2,
            current_page: Number(page),
            page_size: 2,
          },
        } as LibraryAgentResponse;
      }),
    );

    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });
    await openTab("Workflows");

    expect(await screen.findByText("Nobody's Job")).toBeDefined();
    expect(pagesRequested).toEqual(["1", "2"]);
  });

  test("loads every workflow card's details in a few batched requests, not one per card", async () => {
    // A user with a big library: one request per card sent 205 at once.
    const agents = Array.from({ length: 120 }, (_, i) =>
      makeLibraryAgent({
        id: `lib-${String(i).padStart(3, "0")}`,
        graph_id: `graph-many-${i}`,
        name: `Workflow ${i}`,
        execution_count: i,
      }),
    );
    const singleReads: string[] = [];
    const batchSizes: number[] = [];
    function countLibraryReads({ request }: { request: Request }) {
      const url = new URL(request.url);
      if (url.pathname.endsWith("/api/library/agents/batch")) {
        batchSizes.push(url.searchParams.getAll("ids").length);
      } else if (/\/api\/library\/agents\/lib-[^/]+$/.test(url.pathname)) {
        singleReads.push(url.pathname);
      }
    }
    server.use(
      getGetV2ListLibraryAgentsMockHandler200({
        ...libraryResponse(agents),
        pagination: {
          total_items: agents.length,
          total_pages: 1,
          current_page: 1,
          page_size: agents.length,
        },
      } as LibraryAgentResponse),
      getGetV2GetLibraryAgentsByIdsMockHandler200(({ request }) => {
        const ids = new URL(request.url).searchParams.getAll("ids");
        return agents.filter((agent) => ids.includes(agent.id));
      }),
    );
    server.events.on("request:start", countLibraryReads);

    try {
      render(<AutopilotPage />);
      await screen.findByRole("heading", { name: "Otto" });
      await openTab("Workflows");

      expect(await screen.findAllByTestId("expert-workflow-row")).toHaveLength(
        120,
      );
      const lastCard = (await screen.findByText("Workflow 119")).closest(
        "[data-testid='expert-workflow-row']",
      ) as HTMLElement;
      expect(await within(lastCard).findByText(/119 runs/)).toBeDefined();
      expect(batchSizes.sort((a, b) => a - b)).toEqual([20, 50, 50]);
      expect(singleReads).toEqual([]);
    } finally {
      server.events.removeListener("request:start", countLibraryReads);
    }
  }, 30_000);

  test("lists the library skills no expert has claimed as Otto's", async () => {
    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });

    await openTab("Skills");

    expect(screen.getByText("Otto's Skills")).toBeDefined();
    const list = screen.getByRole("list", { name: "Otto skills" });
    const rows = within(list).getAllByTestId("expert-skill-row");
    expect(
      rows.map(
        (row) => within(row).getByText(/^(Bookkeeping|Research)$/).textContent,
      ),
    ).toEqual(["Bookkeeping", "Research"]);
    expect(within(list).getByText("Dig up sources")).toBeDefined();
    expect(within(list).queryByRole("button", { name: /Remove/ })).toBeNull();
  });

  test("tells you when the team has nothing set up yet", async () => {
    server.use(
      getListExpertsMockHandler([]),
      getGetV1ListExecutionSchedulesForAUserMockHandler([]),
      getGetV2ListLibraryAgentsMockHandler200(libraryResponse([])),
      getListCopilotSkillsMockHandler200([]),
    );

    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });

    await openTab("Workflows");
    expect(screen.getByText(/No workflows yet/)).toBeDefined();

    await openTab("Skills");
    expect(screen.getByText(/No skills yet/)).toBeDefined();

    await openTab("Schedules");
    expect(screen.getByText(/No schedules yet/)).toBeDefined();
  });

  test.each([
    ["off", false, "your team"],
    ["on", true, "an expert"],
  ])(
    "says who runs a schedule, with organizations %s, before there is one",
    async (_state, organizations, runBy) => {
      server.use(
        getGetV1ListExecutionSchedulesForAUserMockHandler([]),
        serveOrganizations(organizations),
      );
      render(<AutopilotPage />);
      await screen.findByRole("heading", { name: "Otto" });

      await openTab("Schedules");

      expect(
        await screen.findByText(
          `Put a workflow on a schedule and ${runBy} runs it for you, on time, every time.`,
        ),
      ).toBeDefined();
    },
  );

  test("offers a retry when the team fails to load", async () => {
    const user = userEvent.setup();
    let failures = 0;
    server.use(
      http.get("/api/proxy/api/experts", () => {
        failures += 1;
        return failures === 1
          ? HttpResponse.json({ detail: "boom" }, { status: 500 })
          : HttpResponse.json([maria]);
      }),
    );

    render(<AutopilotPage />);

    expect(
      await screen.findByText("We could not load your team."),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: /try again/i }));

    expect(await screen.findByRole("heading", { name: "Otto" })).toBeDefined();
    expect(failures).toBe(2);
  });

  test("loads Otto without a rollout flag", async () => {
    render(<AutopilotPage />);
    expect(await screen.findByRole("heading", { name: "Otto" })).toBeDefined();
    expect(notFoundMock).not.toHaveBeenCalled();
  });

  test("says Team on the way back and over the schedules while organizations are off", async () => {
    server.use(serveOrganizations(false));
    render(<AutopilotPage />);
    await screen.findByRole("heading", { name: "Otto" });

    expect(
      screen.getByRole("link", { name: "Back to Team" }).getAttribute("href"),
    ).toBe("/experts");
    await openTab("Schedules");
    expect(screen.getByText("Team schedules")).toBeDefined();
  });

  test("says Experts on the way back and over the schedules where organizations are on", async () => {
    server.use(serveOrganizations(true));
    render(<AutopilotPage />);

    const back = await screen.findByRole("link", { name: "Back to Experts" });
    expect(back.getAttribute("href")).toBe("/experts");
    expect(screen.queryByRole("link", { name: "Back to Team" })).toBeNull();
    await openTab("Schedules");
    expect(screen.getByText("Expert schedules")).toBeDefined();
    expect(screen.queryByText("Team schedules")).toBeNull();
  });
});

function serveOrganizations(enabled: boolean) {
  return getGetFeatureFlagsMockHandler({
    flags: { [Flag.SHOW_ORG_SETTINGS]: enabled },
    configured: true,
  });
}
