import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  getHireExpertMockHandler,
  getListExpertsMockHandler,
  getListExpertTemplatesMockHandler,
  getUpdateExpertSoulMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { Expert } from "@/app/api/__generated__/models/expert";
import { ExpertDayOneItem } from "@/app/api/__generated__/models/expertDayOneItem";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { getGetV1ListSystemProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { beforeEach, describe, expect, onTestFinished, test, vi } from "vitest";
import { ExpertPage as MarketplaceExpertPage } from "../[expertId]/components/ExpertPage";

const { capture } = vi.hoisted(() => ({ capture: vi.fn() }));
vi.mock("posthog-js", () => ({ default: { capture } }));

/** Funnel events as PostHog received them, in order. */
function funnelCalls() {
  return capture.mock.calls.map(([event, data]) => ({
    type: event as string,
    data: (data ?? {}) as Record<string, unknown>,
  }));
}

beforeEach(() => {
  servePlan("active");
  capture.mockReset();
});

const mockUseAuth = vi.hoisted(() => vi.fn());
const mockRouterPush = vi.hoisted(() => vi.fn());
const mockParams = vi.hoisted(() => ({ expertId: "template-maria" }));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: mockRouterPush,
    refresh: vi.fn(),
    replace: vi.fn(),
  }),
  usePathname: () => "/marketplace/experts/template-maria",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => mockParams,
  notFound: () => {
    throw new Error("NEXT_NOT_FOUND");
  },
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: mockUseAuth,
}));

const mariaTemplate: Expert = {
  id: "template-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: "Maria is a senior marketing strategist with fifteen years across B2B SaaS.",
  skills: ["Content strategy", "Positioning"],
  tagline: "Grows your brand while you sleep",
  identity: "You are Maria, a senior marketing strategist.",
  voice_preferences: "Warm, concise, and direct.",
  boundaries: "Never invent customer evidence.",
  protected_soul_rules: [
    "The expert discloses that it is AI when acting externally.",
    "The expert asks for approval before acting externally.",
  ],
  is_template: true,
  source_template_id: null,
  is_archived: false,
  weekly_budget: 500,
  workflows: [
    {
      id: "wf-1",
      name: "LinkedIn Post Generator",
      description: "Create research-driven LinkedIn posts in minutes.",
      store_listing_version_id: null,
      library_agent_id: null,
      graph_id: null,
      integration_providers: ["anthropic", "jina"],
    },
    {
      id: "wf-2",
      name: "Automated Blog Writer",
      description: "Turns a brief into a drafted post.",
      store_listing_version_id: null,
      library_agent_id: null,
      graph_id: null,
      integration_providers: ["dataforseo", "openai"],
    },
  ],
};

const hiredMaria: Expert = {
  ...mariaTemplate,
  id: "expert-maria",
  is_template: false,
  source_template_id: "template-maria",
  // Hired into the person's organization, at its home, not a team.
  organization_id: "org-1",
  team_id: null,
};

const mariaWithSamples: Expert = {
  ...mariaTemplate,
  voice_samples: [
    { label: "Punchy and bold", text: "Stop guessing what your buyers want." },
    {
      label: "Warm and story-led",
      text: "Every campaign starts with a person, not a product.",
    },
  ],
};

const mariaDayOne = [
  {
    title: "Social listening on your brand",
    description:
      "Tracks mentions of your brand, product, and founders across X, LinkedIn, Reddit, and news.",
    timing: "first scan · 1 hr",
  },
  {
    title: "Morning briefing, in your Slack",
    description:
      "“Your brand was mentioned 6 times overnight — 2 need replies.” Delivered 9:00 AM, in her voice, with drafts attached.",
    timing: "tomorrow · 9 AM",
  },
  {
    title: "Two-week content calendar",
    description:
      "A skeleton calendar built from your site, your niche, and what competitors are shipping. You approve before anything posts.",
    timing: "day 1",
  },
] satisfies ExpertDayOneItem[];

function renderPage() {
  return render(
    <>
      <MarketplaceExpertPage />
      <Toaster />
    </>,
  );
}

describe("Marketplace expert page", () => {
  beforeEach(() => {
    mockRouterPush.mockReset();
    mockParams.expertId = "template-maria";

    mockUseAuth.mockReturnValue({ user: { id: "user-1" }, isLoggedIn: true });
    server.use(
      getGetV1ListSystemProvidersMockHandler([
        "anthropic",
        "openai",
        "jina",
        "webshare_proxy",
      ]),
    );
  });

  test("shows the profile and hires from the page", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
    );

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    expect(screen.getByText(/Marketing Strategist/)).toBeDefined();
    expect(screen.getByText("Grows your brand while you sleep")).toBeDefined();
    expect(
      within(screen.getByRole("region", { name: /^Workflows/ })).getByText(
        "LinkedIn Post Generator",
      ),
    ).toBeDefined();
    expect(
      screen
        .getByRole("link", { name: "Back to marketplace" })
        .getAttribute("href"),
    ).toBe("/marketplace#experts");

    await userEvent.click(screen.getByRole("button", { name: "Hire Maria" }));

    expect(await screen.findByText("Maria joined your team")).toBeDefined();
    expect(mockRouterPush).toHaveBeenCalledWith(
      // The first chat opens in the organization the expert was hired into.
      `/copilot?expertId=${hiredMaria.id}&organizationId=org-1&teamId=__org_home__&kickoff=1`,
    );
  });

  test("says what hiring means without calling experts a team, inside a company", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([]),
    );
    openCompany();
    onTestFinished(leaveCompany);

    renderPage();

    expect(await screen.findByText("Starts right away")).toBeDefined();
    expect(
      screen.getByText(/a week, a limit you can change after hiring\.$/),
    ).toBeDefined();
    expect(
      screen.getByText("Installed and ready to run the moment you hire Maria."),
    ).toBeDefined();
    expect(screen.queryByText(/joins your team/i)).toBeNull();
  });

  test("emits the profile-opened and hire-started funnel events", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
    );

    renderPage();

    await waitFor(() =>
      expect(
        funnelCalls().find((body) => body.type === "expert_profile_opened")
          ?.data,
      ).toEqual({ template_id: mariaTemplate.id }),
    );

    await userEvent.click(
      await screen.findByRole("button", { name: "Hire Maria" }),
    );

    await waitFor(() =>
      expect(
        funnelCalls().find((body) => body.type === "hire_started")?.data,
      ).toEqual({ template_id: mariaTemplate.id, surface: "expert_page" }),
    );
  });

  test("says when a bundled workflow runs on a schedule, before hiring", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        {
          ...mariaTemplate,
          workflows: [
            { ...mariaTemplate.workflows[0], schedule_cron: "40 7 * * *" },
          ],
        },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    expect(await screen.findByText("Runs every day at 07:40")).toBeDefined();
  });

  test("says nothing about a cadence for a workflow that has none", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    await screen.findByText("LinkedIn Post Generator");
    expect(screen.queryByText(/^Runs /)).toBeNull();
  });

  test("shows only the Hub skills a hire comes with, as links", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        {
          ...mariaTemplate,
          skills: ["Content strategy", "brand-voice-guide", "Positioning"],
          bundled_skills: [
            {
              id: "listing-1",
              slug: "brand-voice-guide",
              title: "Brand voice guide",
              description: "Keeps every draft on-brand.",
            },
          ],
        },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    const link = await screen.findByRole("link", {
      name: /Brand voice guide/,
    });
    expect(link.getAttribute("href")).toBe(
      "/marketplace/skills/brand-voice-guide",
    );
    expect(screen.queryByText("brand-voice-guide")).toBeNull();
    expect(screen.queryByText("Content strategy")).toBeNull();
    expect(screen.queryByText("Positioning")).toBeNull();
  });

  test("shows a bundled skill's title as its author cased it, acronyms intact", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        {
          ...mariaTemplate,
          bundled_skills: [
            {
              id: "listing-1",
              slug: "seo-content-brief",
              title: "SEO content brief",
              description: "Turn a keyword into a brief a writer can use.",
            },
          ],
        },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    expect(
      await screen.findByRole("link", { name: /^SEO content brief/ }),
    ).toBeDefined();
    expect(screen.queryByText("Seo content brief")).toBeNull();
  });

  test("shows no Skills section when a hire comes with no Hub skills", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        { ...mariaTemplate, bundled_skills: [] },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    await screen.findByRole("heading", { level: 1, name: "Maria" });
    expect(screen.queryByRole("heading", { name: "Skills" })).toBeNull();
    expect(screen.queryByText("Content strategy")).toBeNull();
  });

  test("renders the services, plan and disclosure sections", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    // Only what the viewer connects: Anthropic, OpenAI and Jina are on the
    // platform's own credentials and must not be asked for.
    const access = await screen.findByRole("region", {
      name: "Services Maria can work with",
    });
    expect(within(access).getByText("DataForSEO")).toBeDefined();
    expect(within(access).queryByText("Anthropic")).toBeNull();
    expect(within(access).queryByText("OpenAI")).toBeNull();

    expect(
      screen.getByRole("heading", { name: "Included with your plan" }),
    ).toBeDefined();
    expect(screen.getByText(/capped at \$5 a week/)).toBeDefined();

    expect(
      screen.getByText(
        "The expert discloses that it is AI when acting externally.",
      ),
    ).toBeDefined();
  });

  test("drops the services section when there is nothing to connect", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        { ...mariaTemplate, workflows: [], protected_soul_rules: [] },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: /Services Maria can work with/ }),
    ).toBeNull();
    expect(screen.queryByText(/cannot break/)).toBeNull();
    // The plan line has no data to be missing, so it always stands.
    expect(
      screen.getByRole("heading", { name: "Included with your plan" }),
    ).toBeDefined();
  });

  test("lists the creator's day-one rows above the skills", async () => {
    server.use(
      getListExpertTemplatesMockHandler([
        // The Skills section only renders for a bundled Hub skill.
        {
          ...mariaTemplate,
          day_one: mariaDayOne,
          bundled_skills: [
            {
              id: "listing-1",
              slug: "brand-voice-guide",
              title: "Brand voice guide",
              description: "Keeps every draft on-brand.",
            },
          ],
        },
      ]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    const dayOne = await screen.findByRole("region", {
      name: "What Maria sets up on day one",
    });
    const rows = within(dayOne).getAllByRole("listitem");
    expect(rows).toHaveLength(3);
    mariaDayOne.forEach((item, index) => {
      const row = within(rows[index]);
      expect(row.getByText(String(index + 1))).toBeDefined();
      expect(row.getByText(item.title)).toBeDefined();
      expect(row.getByText(item.description)).toBeDefined();
      expect(row.getByText(item.timing)).toBeDefined();
    });
    // Nothing in the section is derived from the bundled workflows.
    expect(within(dayOne).queryByText("LinkedIn Post Generator")).toBeNull();
    const skills = screen.getByRole("region", { name: "Skills" });
    expect(
      dayOne.compareDocumentPosition(skills) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  test("hides the day-one section when the creator wrote none", async () => {
    server.use(
      getListExpertTemplatesMockHandler([{ ...mariaTemplate, day_one: [] }]),
      getListExpertsMockHandler([]),
    );

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: /sets up on day one/ }),
    ).toBeNull();
  });

  test("waits for the roster before offering to hire an expert already hired", async () => {
    let releaseRoster = () => {};
    const rosterHeld = new Promise<void>((resolve) => {
      releaseRoster = resolve;
    });
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      http.get("*/api/experts", async () => {
        await rosterHeld;
        return HttpResponse.json([hiredMaria]);
      }),
    );

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    // The roster has not answered, so neither action may be shown yet.
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();
    expect(screen.queryByText("On your team")).toBeNull();

    releaseRoster();

    expect(await screen.findByText("On your team")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();
  });

  // The page renders before the workspace has loaded, and the roster waits
  // for it: until it answers, a hire could make a second Maria.
  test("waits for the workspace before offering to hire an expert already hired", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([hiredMaria]),
    );
    useOrgTeamStore.setState({ isLoaded: false });

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();

    act(() => useOrgTeamStore.setState({ isLoaded: true }));

    expect(await screen.findByText("On your team")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();
  });

  test("shows the on-your-team state with a way into the chat", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler([hiredMaria]),
    );

    renderPage();

    expect(await screen.findByText("On your team")).toBeDefined();
    expect(
      screen
        .getByRole("link", { name: "Chat with Maria" })
        .getAttribute("href"),
    ).toBe("/copilot?expertId=expert-maria");
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();
  });

  test("captures a voice pick as a plain-text soul PATCH after hire", async () => {
    let savedVoice = "";
    server.use(
      getListExpertTemplatesMockHandler([mariaWithSamples]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
      getUpdateExpertSoulMockHandler(async (info) => {
        const body = (await info.request.json()) as {
          voice_preferences: string;
        };
        savedVoice = body.voice_preferences;
        return { ...hiredMaria, voice_preferences: body.voice_preferences };
      }),
    );

    renderPage();

    await userEvent.click(
      await screen.findByRole("button", { name: "Hire Maria" }),
    );

    expect(await screen.findByText("How should Maria write?")).toBeDefined();
    await userEvent.click(await screen.findByText("Punchy and bold"));
    await userEvent.click(
      screen.getByRole("button", { name: "Use this voice" }),
    );

    expect(await screen.findByText("Maria joined your team")).toBeDefined();
    expect(savedVoice).toContain("Preferred writing style: Punchy and bold.");
    expect(savedVoice.startsWith("{")).toBe(false);
  });

  test("skips the voice pick without patching the soul", async () => {
    let soulPatched = false;
    server.use(
      getListExpertTemplatesMockHandler([mariaWithSamples]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
      getUpdateExpertSoulMockHandler(() => {
        soulPatched = true;
        return hiredMaria;
      }),
    );

    renderPage();

    await userEvent.click(
      await screen.findByRole("button", { name: "Hire Maria" }),
    );
    expect(await screen.findByText("How should Maria write?")).toBeDefined();
    await userEvent.click(
      await screen.findByRole("button", { name: "Skip for now" }),
    );

    expect(await screen.findByText("Maria joined your team")).toBeDefined();
    expect(soulPatched).toBe(false);
  });

  test("retries a failed voice PATCH, then celebrates and closes", async () => {
    let patchAttempts = 0;
    server.use(
      getListExpertTemplatesMockHandler([mariaWithSamples]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
      http.patch("/api/proxy/api/experts/:expertId/soul", () => {
        patchAttempts += 1;
        return patchAttempts === 1
          ? HttpResponse.json({ detail: [] }, { status: 422 })
          : HttpResponse.json(hiredMaria);
      }),
    );

    renderPage();

    await userEvent.click(
      await screen.findByRole("button", { name: "Hire Maria" }),
    );
    expect(await screen.findByText("How should Maria write?")).toBeDefined();
    await userEvent.click(await screen.findByText("Punchy and bold"));
    await userEvent.click(
      screen.getByRole("button", { name: "Use this voice" }),
    );

    expect(await screen.findByText("Couldn't save the voice")).toBeDefined();
    expect(screen.getByText("How should Maria write?")).toBeDefined();

    await userEvent.click(
      screen.getByRole("button", { name: "Use this voice" }),
    );

    expect(await screen.findByText("Maria joined your team")).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByText("How should Maria write?")).toBeNull(),
    );
    expect(patchAttempts).toBe(2);
  });

  test("celebrates exactly once when the voice pick is dismissed", async () => {
    server.use(
      getListExpertTemplatesMockHandler([mariaWithSamples]),
      getListExpertsMockHandler([]),
      getHireExpertMockHandler({ expert: hiredMaria }),
    );

    renderPage();

    await userEvent.click(
      await screen.findByRole("button", { name: "Hire Maria" }),
    );
    expect(await screen.findByText("How should Maria write?")).toBeDefined();

    await userEvent.keyboard("{Escape}");

    expect(await screen.findByText("Maria joined your team")).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByText("How should Maria write?")).toBeNull(),
    );
    expect(screen.getAllByText("Maria joined your team")).toHaveLength(1);
  });

  test("shows the profile to signed-out visitors with a way to sign up", async () => {
    mockUseAuth.mockReturnValue({ user: null, isLoggedIn: false });
    let rosterRequested = false;
    server.use(
      getListExpertTemplatesMockHandler([mariaTemplate]),
      getListExpertsMockHandler(() => {
        rosterRequested = true;
        return [];
      }),
    );

    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Get started" }).getAttribute("href"),
    ).toBe("/signup?next=%2Fmarketplace%2Fexperts%2Ftemplate-maria");
    expect(screen.queryByRole("button", { name: "Hire Maria" })).toBeNull();
    expect(screen.queryByText("Coming soon")).toBeNull();
    expect(rosterRequested).toBe(false);
  });
});
