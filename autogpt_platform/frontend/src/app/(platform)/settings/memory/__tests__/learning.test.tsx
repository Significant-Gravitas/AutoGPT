import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import {
  servePlan,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import {
  getListExpertsMockHandler200,
  getListExpertsResponseMock200,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetMyMemoryOverviewMockHandler200,
  getListMyMemoryFactsMockHandler200,
} from "@/app/api/__generated__/endpoints/memory/memory.msw";
import {
  getDecideSkillLearningProposalMockHandler200,
  getGetSkillLearningDetailMockHandler200,
  getListSkillLearningDecisionsMockHandler200,
  getListSkillLearningHistoryMockHandler200,
  getRestoreLearnedSkillVersionMockHandler200,
} from "@/app/api/__generated__/endpoints/skill-learning/skill-learning.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { SkillLearningDetail } from "@/app/api/__generated__/models/skillLearningDetail";
import { within } from "@testing-library/react";
import { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { server } from "@/mocks/mock-server";

let learningEnabled = true;

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => {
  const actual =
    await importActual<typeof import("@/app/(platform)/copilot/helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === "dream-skill-learning-enabled" && learningEnabled,
  };
});

import SettingsMemoryPage from "../page";

const proposal: SkillVersionSummary = {
  id: "ver-9",
  skill_name: "csv-import-checks",
  expert_id: "expert-1",
  version: 4,
  origin: "saved_overnight",
  origin_label: "Saved overnight",
  summary: "Added a duplicate column check",
  state: "needs_decision",
  state_label: "Needs your decision",
  state_reason: "automatic improvements are off for this skill",
  created_at: new Date("2026-09-14T03:00:00Z"),
  description: "Import a CSV",
  triggers: [],
  body: "## Steps\n1. Reject duplicate columns\n",
  evidence: [],
  limits: [],
  sources: [],
  use: {
    version_id: "ver-9",
    loads: 0,
    checks_passed: 0,
    checks_failed: 0,
    reported_working: 0,
    reported_failed: 0,
    stopped_mid_use: 0,
    unknown: 0,
    reuse_label: "Not yet reused",
  },
  base_version_id: "ver-3",
  restored_from_version_id: null,
  blocked_pattern_class: null,
  blocked_step: null,
};

const graphRequests: string[] = [];
function recordGraphRequest({ request }: { request: Request }) {
  if (/\/api\/memory\/.*(facts|overview)/.test(request.url))
    graphRequests.push(request.url);
}
afterEach(() => {
  server.events.removeListener("request:start", recordGraphRequest);
  if (process.env.NEXT_PUBLIC_GRAPH_MEMORY === "disabled")
    expect(graphRequests).toEqual([]);
  vi.unstubAllEnvs();
});

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", undefined);
  graphRequests.length = 0;
  server.events.on("request:start", recordGraphRequest);
  learningEnabled = true;
  resetCopilotChatRegistry();
  window.history.replaceState({}, "", "/settings/memory");
  server.use(
    getListExpertsMockHandler200([]),
    getListMyMemoryFactsMockHandler200({ expert_id: null, items: [] }),
    getGetMyMemoryOverviewMockHandler200({
      expert_id: null,
      facts: 0,
      entities: 0,
      episodes: 0,
    }),
    getListSkillLearningHistoryMockHandler200({
      expert_id: null,
      items: [
        {
          id: "ver-3",
          kind: "version",
          skill_name: "csv-import-checks",
          expert_id: "expert-1",
          created_at: new Date("2026-09-13T03:00:00Z"),
          summary: "Added an encoding check after the previous import failed.",
          origin: "saved_overnight",
          origin_label: "Saved overnight",
          state: "ready",
          state_label: "Ready to use",
          version: 3,
          version_id: "ver-3",
          source: null,
        },
        {
          id: "rev-1",
          kind: "review",
          skill_name: null,
          expert_id: "expert-1",
          created_at: new Date("2026-09-12T03:00:00Z"),
          summary:
            "no concrete outcome (tool check or explicit confirmation) recorded",
          origin: null,
          origin_label: null,
          state: "skipped",
          state_label: "Skipped",
          version: null,
          version_id: null,
          source: null,
        },
      ],
    }),
    getListSkillLearningDecisionsMockHandler200({ items: [proposal] }),
  );
});

it("shows memory data alongside personal learning controls", async () => {
  const facts = vi.fn(() => ({ expert_id: null, items: [] }));
  const overview = vi.fn(() => ({
    expert_id: null,
    facts: 0,
    entities: 0,
    episodes: 0,
  }));
  server.use(
    getListMyMemoryFactsMockHandler200(facts),
    getGetMyMemoryOverviewMockHandler200(overview),
  );
  render(<SettingsMemoryPage />);
  expect(await screen.findByText("Learning history")).toBeDefined();
  expect(screen.getByText("Recent memories")).toBeDefined();
  await waitFor(() => expect(facts).toHaveBeenCalled());
  await waitFor(() => expect(overview).toHaveBeenCalled());
});

it("shows memory controls without a feature flag answer", () => {
  render(<SettingsMemoryPage />);
  expect(screen.getByRole("heading", { name: "Memory" })).toBeDefined();
});

it("keeps memory available when skill learning is disabled", () => {
  learningEnabled = false;
  render(<SettingsMemoryPage />);
  expect(screen.getByRole("heading", { name: "Memory" })).toBeDefined();
});

function recordDecisions() {
  const decide = vi.fn();
  server.use(
    getDecideSkillLearningProposalMockHandler200(
      async ({ request, params }) => {
        decide({ params, body: await request.json() });
        return {
          status: "applied",
          status_label: "Applied",
          reason: "kept current",
          version: null,
          pattern_class: null,
          blocked_step: null,
        };
      },
    ),
  );
  return decide;
}

/** A skill with a proposal for it, opened by link in its drawer at `version`. */
function openInDrawer(version: string) {
  const own = { ...proposal, expert_id: null };
  const ready = { ...own, state: "ready", state_label: "Ready to use" };
  const current = { ...ready, id: "ver-3", version: 3 };
  const old = { ...ready, id: "ver-2", version: 2 };
  server.use(
    getGetSkillLearningDetailMockHandler200({
      skill_name: "csv-import-checks",
      expert_id: null,
      state: "needs_decision",
      state_label: "Needs your decision",
      current_version: current,
      open_decision: own,
      versions: [own, current, old],
      policy: {},
      use: proposal.use!,
    }),
  );
  window.history.replaceState(
    {},
    "",
    `/settings/memory?skill=csv-import-checks&version=${version}`,
  );
}

describe("Settings memory page — learning", () => {
  it("shows learning history with plain explanations and honest skips", async () => {
    render(<SettingsMemoryPage />);

    expect(await screen.findByText("Learning history")).toBeDefined();
    expect(
      await screen.findByText(
        "Added an encoding check after the previous import failed.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "csv-import-checks v3" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "no concrete outcome (tool check or explicit confirmation) recorded",
      ),
    ).toBeDefined();
  });

  it("lists open decisions and records a keep-current decision", async () => {
    const decide = recordDecisions();
    render(<SettingsMemoryPage />);

    expect(await screen.findByText("Needs your decision")).toBeDefined();
    expect(screen.getByText(/Added a duplicate column check/)).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Keep current" }));

    await waitFor(() => expect(decide).toHaveBeenCalledTimes(1));
    expect(decide.mock.calls[0][0]).toMatchObject({
      params: { name: "csv-import-checks", versionId: "ver-9" },
      body: { action: "keep_current" },
    });
  });

  it("opens a skill beside the page, not below it", async () => {
    server.use(
      getGetSkillLearningDetailMockHandler200({
        skill_name: "csv-import-checks",
        expert_id: null,
        state: "ready",
        state_label: "Ready to use",
        current_version: null,
        open_decision: null,
        versions: [],
        policy: {},
        use: proposal.use!,
      }),
    );
    window.history.replaceState(
      {},
      "",
      "/settings/memory?skill=csv-import-checks",
    );
    render(<SettingsMemoryPage />);

    const drawer = await screen.findByRole("complementary", {
      name: "csv-import-checks",
    });
    // Nothing is laid out here: what takes it out of the page's column is the
    // frame around it. That lets clicks through to the page, but not the
    // drawer's own.
    const frame = drawer.parentElement!;
    expect(frame.className.split(" ")).toEqual(
      expect.arrayContaining([
        "fixed",
        "inset-0",
        "pointer-events-none",
        "*:pointer-events-auto",
      ]),
    );
  });

  async function openInCompany(...plan: Parameters<typeof servePlan>) {
    openCompany();
    onTestFinished(leaveCompany);
    const queryClient = new QueryClient();
    server.use(getGetV2ListOrganizationMembersMockHandler([]));
    const asked = servePlan(...plan);
    render(<SettingsMemoryPage />, { queryClient });
    await screen.findAllByRole("button", { name: "Apply change" });
    await untilPlanDrawn(asked, queryClient);
  }

  it("applies no change and starts no chat once the organization's plan has ended, and says so once", async () => {
    await openInCompany("ended");
    expect(whatIsOff()).toEqual([
      "View my summary",
      "Forget a topic…",
      "Apply change",
    ]);
    expect(screen.getAllByText(/^Acme's plan ended on/)).toHaveLength(1);
  });

  it("says once that no change can be applied where graph memory is off", async () => {
    vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", "disabled");
    await openInCompany("canceled");
    expect(whatIsOff()).toEqual(["Apply change"]);
    expect(
      screen.getAllByText(
        /^Acme's plan was canceled\. Skills can be changed again with a new plan\./,
      ),
    ).toHaveLength(1);
  });

  it("switches nothing off while the plan runs", async () => {
    await openInCompany("active");
    expect(whatIsOff()).toEqual([]);
    expect(screen.queryByText(/^Acme/)).toBeNull();
  });

  it("opens a decision on a skill of Otto's own from its name", async () => {
    const own = { ...proposal, expert_id: null };
    server.use(
      getListSkillLearningDecisionsMockHandler200({ items: [own] }),
      getGetSkillLearningDetailMockHandler200({
        skill_name: "csv-import-checks",
        expert_id: null,
        state: "needs_decision",
        state_label: "Needs your decision",
        current_version: null,
        open_decision: own,
        versions: [own],
        policy: {},
        use: proposal.use!,
      }),
    );
    render(<SettingsMemoryPage />);

    const card = await screen.findByTestId("open-decisions-card");
    await userEvent.click(
      within(card).getByRole("button", { name: "csv-import-checks" }),
    );
    const drawer = await screen.findByRole("complementary", {
      name: "csv-import-checks",
    });
    expect((await within(drawer).findAllByText(/^v4/)).length).toBeGreaterThan(
      0,
    );
  });

  it("says in a skill's drawer, on every tab, that skills can't be changed, and lets nobody try", async () => {
    openInDrawer("ver-2");
    await openInCompany("canceled");

    const drawer = within(
      await screen.findByRole("complementary", { name: "csv-import-checks" }),
    );
    for (const [name, off] of [
      [
        "Summary",
        [
          "Apply change",
          "Apply edited alternative",
          "Edit skill",
          "Restore v2",
        ],
      ],
      ["Changes", ["Restore v2"]],
      ["Sources", ["Restore v2"]],
      ["History", ["Restore v4", "Restore v2", "Restore v2"]],
    ] as const) {
      await userEvent.click(drawer.getByRole("tab", { name }));
      expect(whatIsOff([], drawer)).toEqual(off);
      expect(
        drawer.getAllByText(/^Acme's plan was canceled\. Skills can be added/),
      ).toHaveLength(1);
    }
  });

  it.each(
    (["ended", "canceled", "none"] as const).flatMap((plan) => [
      { plan, place: "on the page" },
      { plan, place: "in the skill's drawer" },
    ]),
  )(
    "keeps a skill as it is $place, with plan: $plan",
    async ({ plan, place }) => {
      const decide = recordDecisions();
      openInDrawer("ver-9");
      await openInCompany(plan);
      const where =
        place === "on the page"
          ? screen.getByTestId("open-decisions-card")
          : await screen.findByRole("complementary", {
              name: "csv-import-checks",
            });

      await userEvent.click(
        await within(where).findByRole("button", { name: "Keep current" }),
      );

      await waitFor(() => expect(decide).toHaveBeenCalledTimes(1));
      expect(decide.mock.calls[0][0].body).toMatchObject({
        action: "keep_current",
      });
    },
  );

  it("starts a chat on the person's own AI connection without a plan, and applies no change", async () => {
    await openInCompany("none", { hasOwnConnection: true });
    expect(
      screen.getByText(
        /^Acme has no plan yet\. Skills can be changed when it has one\./,
      ),
    ).toBeDefined();
    expect(whatIsOff()).toEqual(["Apply change"]);
  });

  it("opens a personal skill's exact version from history and restores it without an expert id", async () => {
    const detailRequests: string[] = [];
    const restore = vi.fn();
    const personal: SkillLearningDetail = {
      skill_name: "csv-import-checks",
      expert_id: null,
      state: "ready",
      state_label: "Ready to use",
      current_version: {
        ...proposal,
        id: "ver-3",
        version: 3,
        expert_id: null,
        state: "ready",
        state_label: "Ready to use",
      },
      open_decision: null,
      versions: [
        {
          ...proposal,
          id: "ver-3",
          version: 3,
          expert_id: null,
          state: "ready",
          state_label: "Ready to use",
        },
        {
          ...proposal,
          id: "ver-2",
          version: 2,
          expert_id: null,
          state: "ready",
          state_label: "Ready to use",
          origin: "saved_during_work",
          origin_label: "Saved during work",
        },
      ],
      policy: { auto_improve: true, learning_paused: false, use_paused: false },
      use: proposal.use!,
    };
    server.use(
      getListSkillLearningHistoryMockHandler200({
        expert_id: null,
        items: [
          {
            id: "ver-3",
            kind: "version",
            skill_name: "csv-import-checks",
            expert_id: null,
            created_at: new Date("2026-09-13T03:00:00Z"),
            summary:
              "Added an encoding check after the previous import failed.",
            origin: "saved_overnight",
            origin_label: "Saved overnight",
            state: "ready",
            state_label: "Ready to use",
            version: 3,
            version_id: "ver-3",
            source: null,
          },
        ],
      }),
      getGetSkillLearningDetailMockHandler200(({ request }) => {
        detailRequests.push(request.url);
        return personal;
      }),
      getRestoreLearnedSkillVersionMockHandler200(async ({ request }) => {
        restore({ url: request.url, body: await request.json() });
        return {
          status: "applied",
          status_label: "Applied",
          reason: "Restored by the owner (from v2)",
          version: null,
          pattern_class: null,
          blocked_step: null,
        };
      }),
    );
    render(<SettingsMemoryPage />);

    await userEvent.click(
      await screen.findByRole("button", { name: "csv-import-checks v3" }),
    );
    const panel = await screen.findByRole("complementary", {
      name: "csv-import-checks",
    });
    expect(await within(panel).findByTestId("reuse-label")).toBeDefined();
    expect(detailRequests[0]).not.toContain("expert_id");

    await userEvent.click(within(panel).getByRole("tab", { name: "History" }));
    await userEvent.click(
      await within(panel).findByRole("button", { name: "Restore v2" }),
    );
    await waitFor(() => expect(restore).toHaveBeenCalledTimes(1));
    expect(restore.mock.calls[0][0].url).not.toContain("expert_id");
    expect(restore.mock.calls[0][0].body).toEqual({ version_id: "ver-2" });
  });

  it("deep links from a chat chip open the requested personal version", async () => {
    window.history.replaceState(
      {},
      "",
      "/settings/memory?skill=csv-import-checks&version=ver-2",
    );
    server.use(
      getGetSkillLearningDetailMockHandler200({
        skill_name: "csv-import-checks",
        expert_id: null,
        state: "ready",
        state_label: "Ready to use",
        current_version: {
          ...proposal,
          id: "ver-3",
          version: 3,
          expert_id: null,
          state: "ready",
          state_label: "Ready to use",
        },
        open_decision: null,
        versions: [
          {
            ...proposal,
            id: "ver-3",
            version: 3,
            expert_id: null,
            state: "ready",
            state_label: "Ready to use",
          },
          {
            ...proposal,
            id: "ver-2",
            version: 2,
            expert_id: null,
            state: "invalidated",
            state_label: "Archived (source unavailable)",
          },
        ],
        policy: {
          auto_improve: true,
          learning_paused: false,
          use_paused: false,
        },
        use: proposal.use!,
      }),
    );
    render(<SettingsMemoryPage />);

    const panel = await screen.findByRole("complementary", {
      name: "csv-import-checks",
    });
    expect(
      (await within(panel).findByTestId("version-state")).textContent,
    ).toBe("Archived (source unavailable)");
    expect(within(panel).getByText(/Skill now: Ready to use/)).toBeDefined();
    const restore = within(panel).getByRole("button", { name: "Restore v2" });
    expect(restore.hasAttribute("disabled")).toBe(true);
  });
});

it("keeps learning off under its own flag when graph memory is disabled", async () => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", "disabled");
  learningEnabled = false;
  const history = vi.fn(() => ({ expert_id: null, items: [] }));
  const decisions = vi.fn(() => ({ items: [] }));
  server.use(
    getListSkillLearningHistoryMockHandler200(history),
    getListSkillLearningDecisionsMockHandler200(decisions),
  );
  render(<SettingsMemoryPage />);
  expect(
    await screen.findByText(
      "Long-term memory is unavailable on this installation.",
    ),
  ).toBeDefined();
  expect(screen.queryByText("Learning history")).toBeNull();
  expect(screen.queryByText("Needs your decision")).toBeNull();
  expect(history).not.toHaveBeenCalled();
  expect(decisions).not.toHaveBeenCalled();
});

it("shows learning history and pending decisions when graph memory is disabled", async () => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", "disabled");
  render(<SettingsMemoryPage />);
  expect(
    await screen.findByText(
      "Long-term memory is unavailable on this installation.",
    ),
  ).toBeDefined();
  expect(await screen.findByText("Learning history")).toBeDefined();
  expect(
    await screen.findByText(
      "Added an encoding check after the previous import failed.",
    ),
  ).toBeDefined();
  expect(await screen.findByText("Needs your decision")).toBeDefined();
  expect(
    await screen.findByText(/Added a duplicate column check/),
  ).toBeDefined();
});

it("opens an expert skill link without querying graph memory or personal skill data", async () => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", "disabled");
  window.history.replaceState(
    {},
    "",
    "/settings/memory?expert=expert-1&skill=csv-import-checks&version=ver-9",
  );
  const requested: string[] = [];
  server.use(
    getListExpertsMockHandler200([
      {
        ...getListExpertsResponseMock200()[0],
        id: "expert-1",
        name: "Maria",
        is_archived: false,
      },
    ]),
    getGetSkillLearningDetailMockHandler200(({ request }) => {
      requested.push(request.url);
      return {
        skill_name: proposal.skill_name,
        expert_id: "expert-1",
        state: "needs_decision",
        state_label: "Needs your decision",
        current_version: proposal,
        open_decision: proposal,
        versions: [proposal],
        policy: {
          auto_improve: true,
          learning_paused: false,
          use_paused: false,
        },
        use: proposal.use!,
      };
    }),
  );
  render(<SettingsMemoryPage />);
  const panel = await screen.findByRole("complementary", {
    name: "csv-import-checks",
  });
  expect(await within(panel).findByTestId("version-state")).toBeDefined();
  expect(requested.length).toBeGreaterThan(0);
  expect(
    requested.every(
      (url) => new URL(url).searchParams.get("expert_id") === "expert-1",
    ),
  ).toBe(true);
});
