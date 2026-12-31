import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  NuqsTestingAdapter,
  type OnUrlUpdateFunction,
} from "nuqs/adapters/testing";
import { Component, type ReactNode } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import TeamExpertPage from "../page";

const EXPERT_URL = "*/api/orgs/org-acme/workspaces/design/experts/maria";
const TEAM_URL = "*/api/orgs/org-acme/workspaces/design";

const { search } = vi.hoisted(() => ({ search: { value: "" } }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  notFound: () => {
    throw new Error("NEXT_NOT_FOUND");
  },
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(search.value),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const MARIA: TeamExpert = {
  id: "maria",
  organization_id: "org-acme",
  team_id: "design",
  created_at: new Date("2025-11-12T12:00:00Z"),
  created_by_user_id: "user-lee",
  source_template_id: "template-maria",
  name: "Maria",
  avatar_url: null,
  color: "",
  role: "Marketing",
  job_title: "SEO Content Manager",
  tagline: null,
  bio: "I'm Maria. I find the pages that should rank. And I say why they don't.",
  categories: [],
  identity: "",
  voice_preferences: "",
  boundaries: "",
  workflows: [
    {
      id: "w1",
      name: "Search audit",
      description: null,
      store_listing_version_id: "listing",
      library_agent_id: "library-1",
      graph_id: "g1",
    },
    {
      id: "w2",
      name: "Content brief",
      description: null,
      store_listing_version_id: null,
      library_agent_id: "library-2",
      graph_id: "g2",
    },
  ],
  budgets: {
    weekly: 2000,
    daily: 500,
    five_hour: null,
    approval_threshold: 1050,
  },
  connected_providers: [],
  paused_at: null,
  setup_status: "ready",
  setup_failures: [],
};

const MANAGER: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};

let expert: TeamExpert;
let permissions: TeamExpertPermissions;
let status: number;

function member(id: string, name: string, isAdmin: boolean) {
  return {
    id,
    user_id: id,
    email: `${id}@example.com`,
    name,
    is_admin: isAdmin,
    is_billing_manager: false,
    joined_at: new Date("2025-10-01T00:00:00Z"),
  };
}

// Next's own, which shows its page for `notFound`.
class Boundary extends Component<{ children: ReactNode }> {
  state = { isNotFound: false };
  static getDerivedStateFromError() {
    return { isNotFound: true };
  }
  render() {
    return this.state.isNotFound ? "Not found" : this.props.children;
  }
}

function renderPage(onUrlUpdate?: OnUrlUpdateFunction) {
  render(
    <NuqsTestingAdapter searchParams={search.value} onUrlUpdate={onUrlUpdate}>
      <Boundary>
        <TeamExpertPage />
      </Boundary>
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  openCompany();
  search.value = "";
  expert = MARIA;
  permissions = MANAGER;
  status = 200;
  server.use(
    getGetV2ListOrganizationMembersMockHandler([
      { ...member("user-dana", "Dana Reed", false), is_owner: true },
    ]),
    getGetV2ListWorkspaceMembersMockHandler([
      member("nadia", "Nadia Rahman", true),
      member("user-lee", "Lee Chen", false),
    ]),
    http.get(EXPERT_URL, () =>
      status === 200
        ? HttpResponse.json({ expert, permissions })
        : HttpResponse.json({ detail: "Expert not found" }, { status }),
    ),
    http.get(TEAM_URL, () =>
      HttpResponse.json({
        id: "design",
        name: "Design",
        slug: null,
        description: null,
        is_default: false,
        join_policy: "PRIVATE",
        org_id: "org-acme",
        member_count: 5,
        is_member: true,
        created_at: "2025-10-01T00:00:00Z",
      }),
    ),
  );
});

afterEach(leaveCompany);

describe("A team's expert's page", () => {
  it("says whose expert it is and what it may spend", async () => {
    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    const team = screen.getByRole("link", { name: "Design's expert" });
    expect(team.getAttribute("href")).toBe("/teams/design?tab=experts");
    expect(screen.getByText("· 5 members")).toBeDefined();
    expect(screen.getByLabelText("Private team")).toBeDefined();
    expect(
      within(screen.getByRole("region", { name: "Maria budget" })).getByText(
        "$20 a week",
      ),
    ).toBeDefined();
    expect(
      screen.getByText("Chat with a team's expert is not ready yet."),
    ).toBeDefined();
    expect(
      screen
        .getByRole("link", { name: "Back to Experts" })
        .getAttribute("href"),
    ).toBe("/experts");
    // Only what is built.
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual([
      "Overview",
      "Workflows",
      "Limits",
    ]);
  });

  it("opens on what the expert says of itself, and who hired it", async () => {
    renderPage();
    expect(
      await screen.findByText("I'm Maria. I find the pages that should rank."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^I'm Maria/ })).toBeNull();
    expect(screen.getByText("You hired Maria on Nov 12, 2025.")).toBeDefined();
  });

  it("shortens the own words on a phone alone, and opens them there", async () => {
    const width = window.innerWidth;
    window.innerWidth = 390;
    onTestFinished(() => {
      window.innerWidth = width;
    });
    renderPage();
    const words = await screen.findByRole("button", { name: /^I'm Maria\./ });
    expect(words.getAttribute("aria-expanded")).toBe("false");
    await userEvent.click(words);
    expect(words.getAttribute("aria-expanded")).toBe("true");
  });

  it("names who hired it, or says only when", async () => {
    expert = { ...MARIA, created_by_user_id: "user-dana" };
    renderPage();
    expect(
      await screen.findByText("Dana Reed hired Maria on Nov 12, 2025."),
    ).toBeDefined();
  });

  it("tells a member who manages the team's experts", async () => {
    permissions = {
      ...MANAGER,
      access: "team_member",
      can_manage: false,
      can_stop: false,
    };
    renderPage();
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
    expect(screen.queryByText(/hired Maria/)).toBeNull();
  });

  it("says that it couldn't read who manages the experts, and tries again", async () => {
    let canAnswer = false;
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/design/members", () =>
        canAnswer
          ? HttpResponse.json([member("nadia", "Nadia Rahman", true)])
          : HttpResponse.json({ detail: "Busy" }, { status: 500 }),
      ),
    );
    permissions = {
      ...MANAGER,
      access: "team_member",
      can_manage: false,
      can_stop: false,
    };
    renderPage();
    const failure = await screen.findByRole("alert");
    expect(failure.textContent).toContain(
      "Couldn't load who manages Design's experts.",
    );
    canAnswer = true;
    await userEvent.click(
      within(failure).getByRole("button", { name: "Try again" }),
    );
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps the tab in the address, and lists the workflows", async () => {
    const urls = vi.fn<OnUrlUpdateFunction>();
    renderPage(urls);
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );

    const list = await screen.findByRole("region", { name: "Workflows" });
    expect(
      within(list)
        .getAllByRole("listitem")
        .map((row) => row.textContent),
    ).toEqual(["Search audit", "Content brief"]);
    // One from the Marketplace opens nothing.
    expect(
      within(list)
        .getAllByRole("link")
        .map((link) => link.getAttribute("href")),
    ).toEqual([
      // In the expert's team, whichever one the person works in.
      "/library/agents/library-2?organizationId=org-acme&teamId=design",
    ]);
    await waitFor(() =>
      expect(urls.mock.lastCall?.[0]).toMatchObject({
        queryString: "?tab=workflows",
        options: { history: "push" },
      }),
    );
  });

  it.each([
    ["the week", undefined, "Past $10.50 in a week"],
    ["the day", "day" as const, "Past $10.50 in a day"],
  ])(
    "lists what the expert may spend, approval by %s",
    async (_, window, past) => {
      if (expert.budgets) {
        expert = {
          ...expert,
          budgets: { ...expert.budgets, approval_window: window },
        };
      }
      search.value = "?tab=limits";
      renderPage();
      const limits = await screen.findByRole("region", { name: "Limits" });
      expect(
        within(limits)
          .getAllByRole("definition")
          .map((value) => value.textContent),
      ).toEqual(["$20.00 a week", "$5.00 a day", "No limit", past]);
      expect(
        within(limits).getByText(
          "For workflow runs and paid tools. All 5 members of Design share these limits.",
        ),
      ).toBeDefined();
    },
  );

  it("opens the Overview for a tab that isn't there", async () => {
    search.value = "?tab=runs";
    renderPage();
    const tab = await screen.findByRole("tab", { name: "Overview" });
    expect(tab.getAttribute("aria-selected")).toBe("true");
  });

  it("leads back to the team it was opened from", async () => {
    search.value = "?from=team";
    renderPage();
    const back = await screen.findByRole("link", { name: "Back to Design" });
    expect(back.getAttribute("href")).toBe("/teams/design?tab=experts");
  });

  it("marks a paused expert", async () => {
    expert = { ...MARIA, paused_at: new Date("2026-12-28T00:00:00Z") };
    renderPage();
    expect(await screen.findByText("Paused")).toBeDefined();
  });

  it("shows somebody outside the team the profile alone", async () => {
    expert = { ...MARIA, budgets: null, created_by_user_id: null };
    permissions = { ...MANAGER, access: "view", can_manage: false };
    search.value = "?tab=limits";
    renderPage();
    expect(
      await screen.findByRole("link", { name: "Back to Design" }),
    ).toBeDefined();
    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.queryByRole("region", { name: "Limits" })).toBeNull();
    expect(screen.queryByText(/not ready yet/)).toBeNull();
  });

  it("keeps the budget from an owner outside the team", async () => {
    permissions = { ...MANAGER, access: "view", can_manage: false };
    renderPage();
    expect(
      await screen.findByRole("link", { name: "Back to Design" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Maria budget" })).toBeNull();
  });

  it.each([404, 403])(
    "isn't found when the server answers %i",
    async (code) => {
      status = code;
      renderPage();
      expect(await screen.findByText("Not found")).toBeDefined();
    },
  );

  it("isn't found when the team is hidden, though the expert only failed", async () => {
    status = 500;
    server.use(
      http.get(TEAM_URL, () =>
        HttpResponse.json({ detail: "Team not found" }, { status: 404 }),
      ),
    );
    renderPage();
    expect(await screen.findByText("Not found")).toBeDefined();
  });

  it("says that it couldn't load, and tries again", async () => {
    status = 500;
    renderPage();
    const retry = await screen.findByRole("button", { name: /try again/i });
    status = 200;
    await userEvent.click(retry);
    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
  });
});
