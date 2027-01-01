import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { Toaster } from "@/components/molecules/Toast/toaster";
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
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import TeamExpertPage from "../page";

const TEAM_URL = "*/api/orgs/org-acme/workspaces/design";
const EXPERT_URL = `${TEAM_URL}/experts/maria`;

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams("tab=workflows"),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const AUDIT: ExpertWorkflowRef = {
  id: "w-audit",
  name: "Search audit",
  description: null,
  store_listing_version_id: "version-audit",
  library_agent_id: "library-audit",
  graph_id: "g-audit",
};
const BRIEF: ExpertWorkflowRef = {
  id: "w-brief",
  name: "Content brief",
  description: null,
  store_listing_version_id: null,
  library_agent_id: "library-brief",
  graph_id: "g-brief",
};

const MANAGER: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
const MEMBER: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

/** An entry of the library, the team's own unless `over` says otherwise. */
function entry(id: string, name: string, over: Record<string, unknown> = {}) {
  return {
    id: `library-${id}`,
    graph_id: `g-${id}`,
    name,
    description: "",
    image_url: null,
    owner_type: "TEAM",
    can_access_graph: true,
    organization_id: "org-acme",
    team_id: "design",
    ...over,
  };
}

const LISTING = {
  slug: "keyword-finder",
  agent_name: "Keyword finder",
  agent_image: "",
  creator: "Rankwise",
  creator_avatar: "",
  sub_heading: "",
  description: "",
  runs: 10,
  rating: 4,
  agent_graph_id: "g-keyword",
};

let teamName: string;
let expert: TeamExpert;
let permissions: TeamExpertPermissions;
/** The library, a page at a time. */
let library: ReturnType<typeof entry>[][];
let added: unknown[];
let removed: string[];
/** The server's refusal of the next change. */
let refusal: { status: number; detail: string } | null;

const refuse = () =>
  HttpResponse.json({ detail: refusal?.detail }, { status: refusal?.status });

beforeEach(() => {
  openCompany();
  teamName = "Design";
  permissions = MANAGER;
  library = [[entry("brief", "Content brief"), entry("seo", "SEO report")]];
  added = [];
  removed = [];
  refusal = null;
  expert = {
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
    bio: null,
    categories: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    workflows: [AUDIT, BRIEF],
    budgets: null,
    connected_providers: [],
    soul_version: "as-read",
    paused_at: null,
    setup_status: "ready",
    setup_failures: [],
  };
  server.use(
    http.get(EXPERT_URL, () => HttpResponse.json({ expert, permissions })),
    http.get(TEAM_URL, () =>
      HttpResponse.json({
        id: "design",
        name: teamName,
        slug: null,
        description: null,
        is_default: false,
        join_policy: "OPEN",
        org_id: "org-acme",
        member_count: 5,
        is_member: true,
        created_at: "2025-10-01T00:00:00Z",
      }),
    ),
    http.get(`${TEAM_URL}/members`, () => HttpResponse.json([])),
    http.get("*/api/orgs/org-acme/members", () => HttpResponse.json([])),
    http.get("*/api/library/agents", ({ request }) => {
      const params = new URL(request.url).searchParams;
      const page = Number(params.get("page") ?? 1);
      const term = params.get("search_term")?.toLowerCase() ?? "";
      const isTeams = request.headers.get("X-Team-Id") === "design";
      return HttpResponse.json({
        agents: (isTeams ? (library[page - 1] ?? []) : []).filter(({ name }) =>
          name.toLowerCase().includes(term),
        ),
        pagination: {
          total_items: library.flat().length,
          total_pages: library.length,
          current_page: page,
          page_size: 10,
        },
      });
    }),
    http.get("*/api/store/agents", () =>
      HttpResponse.json({
        agents: [LISTING],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 10,
        },
      }),
    ),
    http.get("*/api/store/agents/rankwise/keyword-finder", () =>
      HttpResponse.json({
        ...LISTING,
        store_listing_version_id: "version-keyword",
      }),
    ),
    http.post(`${EXPERT_URL}/workflows`, async ({ request }) => {
      const body = (await request.json()) as Record<string, string>;
      added.push(body);
      if (refusal) return refuse();
      expert = {
        ...expert,
        workflows: [
          ...expert.workflows,
          {
            id: "w-new",
            name: body.library_agent_id ? "SEO report" : "Keyword finder",
            description: null,
            store_listing_version_id: body.store_listing_version_id ?? null,
            library_agent_id: body.library_agent_id ?? "library-keyword",
            graph_id: "g-new",
          },
        ],
      };
      return HttpResponse.json({
        expert,
        permissions,
        workflow_id: "w-new",
        already_there: null,
      });
    }),
    http.delete(`${EXPERT_URL}/workflows/:id`, ({ params }) => {
      removed.push(String(params.id));
      if (refusal) return refuse();
      expert = {
        ...expert,
        workflows: expert.workflows.filter(({ id }) => id !== params.id),
      };
      return new HttpResponse(null, { status: 204 });
    }),
  );
});

afterEach(() => leaveCompany());

async function openTab() {
  render(
    <NuqsTestingAdapter searchParams="?tab=workflows">
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
  );
  return screen.findByRole("region", { name: "Workflows" });
}

async function openPicker() {
  await userEvent.click(
    await screen.findByRole("button", { name: "Add a workflow" }),
  );
  return screen.findByRole("dialog", { name: "Install a workflow on Maria" });
}

async function askToRemove(name: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: `${name} actions` }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Remove from Maria" }),
  );
  return screen.findByRole("dialog", {
    name: `Remove “${name}” from Maria?`,
  });
}

const offered = (picker: HTMLElement) =>
  within(picker)
    .queryAllByTestId("install-workflow-option")
    .map(
      (row) =>
        row.querySelector('[data-slot="install-workflow-picker-option-title"]')
          ?.textContent,
    );

describe("Adding a workflow to a team's expert", () => {
  it("offers what the team made itself and the expert doesn't have", async () => {
    library = [
      [
        entry("brief", "Content brief"),
        // A person's own, which the server doesn't add: it would go with them.
        entry("mine", "My draft", { owner_type: "USER" }),
        // The team keeps it for another expert. It is in the Marketplace.
        entry("kept", "Kept for Sam", { can_access_graph: false }),
        entry("all", "Everyone's", { owner_type: "ORG", team_id: null }),
      ],
      [entry("seo", "SEO report")],
    ];
    const tab = await openTab();
    const picker = await openPicker();

    expect(await within(picker).findByText("SEO report")).toBeDefined();
    expect(offered(picker)).toEqual(["SEO report"]);
    expect(within(picker).getByText("From Design's workflows")).toBeDefined();
    expect(
      within(picker).getByText(
        "Your own workflows can't be added. They would leave Design with you.",
      ),
    ).toBeDefined();

    await userEvent.click(
      within(picker).getByRole("button", { name: "Install SEO report" }),
    );
    expect(await screen.findByText("Installed on Maria")).toBeDefined();
    expect(added).toEqual([{ library_agent_id: "library-seo" }]);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(
      await within(tab).findByRole("link", { name: "SEO report" }),
    ).toBeDefined();
  });

  it("adds one from the Marketplace", async () => {
    const tab = await openTab();
    const picker = await openPicker();
    await userEvent.click(
      within(picker).getByRole("button", { name: "Marketplace" }),
    );
    expect(await within(picker).findByText("by Rankwise")).toBeDefined();
    expect(within(picker).queryByText(/^Your own workflows/)).toBeNull();
    await userEvent.click(
      within(picker).getByRole("button", { name: "Install Keyword finder" }),
    );

    expect(await screen.findByText("Installed on Maria")).toBeDefined();
    expect(added).toEqual([{ store_listing_version_id: "version-keyword" }]);
    expect(await within(tab).findByText("Keyword finder")).toBeDefined();
  });

  it.each([
    ["the same", "this_version", "Already installed on Maria"],
    [
      "an older one",
      "older_version",
      "Maria already has an older version of Keyword finder",
    ],
    [
      "a newer one",
      "newer_version",
      "Maria already has a newer version of Keyword finder",
    ],
  ])(
    "says that the expert has it already: %s",
    async (_what, answer, title) => {
      expert.workflows = [
        AUDIT,
        {
          ...AUDIT,
          id: "w-keyword",
          name: "Keyword finder",
          library_agent_id: "library-keyword",
          graph_id: LISTING.agent_graph_id,
        },
      ];
      server.use(
        http.post(`${EXPERT_URL}/workflows`, () =>
          HttpResponse.json({
            expert,
            permissions,
            workflow_id: "w-keyword",
            already_there: answer,
          }),
        ),
      );
      await openTab();
      const picker = await openPicker();
      await userEvent.click(
        within(picker).getByRole("button", { name: "Marketplace" }),
      );
      await userEvent.click(
        await within(picker).findByRole("button", {
          name: "Install Keyword finder",
        }),
      );
      expect(await screen.findByText(title)).toBeDefined();
      expect(screen.queryByText("Installed on Maria")).toBeNull();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      const link = screen.queryByRole("link", { name: "Open workflow" });
      expect(link?.getAttribute("href")).toBe(
        answer === "older_version"
          ? "/library/agents/library-keyword?organizationId=org-acme&teamId=design"
          : undefined,
      );
    },
  );

  it("starts anew each time it opens", async () => {
    await openTab();
    let picker = await openPicker();
    await userEvent.click(
      within(picker).getByRole("button", { name: "Marketplace" }),
    );
    await userEvent.type(
      within(picker).getByPlaceholderText("Search the Marketplace"),
      "zzz",
    );
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    picker = await openPicker();
    expect(
      within(picker).getByPlaceholderText<HTMLInputElement>(
        "Search Design's workflows",
      ).value,
    ).toBe("");
    expect(await within(picker).findByText("SEO report")).toBeDefined();
  });

  it("leaves a picker alone that was opened after the one it was asked from", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.post(`${EXPERT_URL}/workflows`, async () => {
        await held;
        return HttpResponse.json({ expert, permissions });
      }),
    );
    try {
      await openTab();
      const first = await openPicker();
      await userEvent.click(
        await within(first).findByRole("button", {
          name: "Install SEO report",
        }),
      );
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

      await openPicker();
      answer();
      expect(await screen.findByText("Installed on Maria")).toBeDefined();
      expect(
        screen.getByRole("dialog", { name: "Install a workflow on Maria" }),
      ).toBeDefined();
    } finally {
      // Whatever went wrong, nothing stays held.
      answer();
    }
  });

  it("goes on from the page that failed", async () => {
    // The first page has nothing the expert can get, so the next is read.
    library = [
      [entry("mine", "My draft", { owner_type: "USER" })],
      [entry("seo", "SEO report")],
    ];
    const pages: number[] = [];
    let canAnswer = false;
    server.use(
      http.get("*/api/library/agents", ({ request }) => {
        const page = Number(new URL(request.url).searchParams.get("page"));
        pages.push(page);
        return page === 2 && !canAnswer
          ? HttpResponse.json({ detail: "Busy" }, { status: 500 })
          : undefined;
      }),
    );
    await openTab();
    const picker = await openPicker();
    const failure = await within(picker).findByRole("alert");
    expect(failure.textContent).toContain("Couldn't load these workflows.");
    expect(within(picker).queryByText(/of its own yet/)).toBeNull();

    canAnswer = true;
    pages.length = 0;
    await userEvent.click(
      within(failure).getByRole("button", { name: "Try again" }),
    );
    expect(await within(picker).findByText("SEO report")).toBeDefined();
    expect(pages).toEqual([2]);
  });

  it.each([
    [
      "not allowed",
      403,
      "Only a team admin can manage the team's experts",
      "Only a team admin can manage the team's experts",
    ],
    [
      "changed at the same moment",
      409,
      "This workflow changed in the library at the same moment, so it wasn't added. Try again.",
      "This workflow changed in the library at the same moment, so it wasn't added. Try again.",
    ],
    [
      "gone",
      404,
      "Store listing version 5f0c not found or invalid",
      "This workflow or Maria isn't there any more. Load this page again to see which.",
    ],
    [
      "a fault of the server's",
      500,
      "Internal Server Error",
      "Something went wrong. Please try again.",
    ],
  ])(
    "says why it wasn't installed, and keeps the list open: %s",
    async (_what, status, detail, says) => {
      refusal = { status, detail };
      await openTab();
      const picker = await openPicker();
      await userEvent.click(
        await within(picker).findByRole("button", {
          name: "Install SEO report",
        }),
      );

      expect(
        await screen.findByText("Couldn't install on Maria"),
      ).toBeDefined();
      expect(screen.getByText(says)).toBeDefined();
      expect(screen.queryByText("Installed on Maria")).toBeNull();
      expect(screen.getByRole("dialog")).toBeDefined();
    },
  );

  it.each([
    ["none", [AUDIT], "Design has no workflows of its own yet."],
    [
      "none that Maria doesn't have",
      [AUDIT, BRIEF],
      "Maria has all of Design's own workflows already.",
    ],
  ])("says that the team has %s", async (_what, workflows, words) => {
    expert.workflows = workflows;
    library = [
      workflows.includes(BRIEF) ? [entry("brief", "Content brief")] : [],
    ];
    await openTab();
    const picker = await openPicker();
    expect(await within(picker).findByText(words)).toBeDefined();

    await userEvent.type(
      within(picker).getByRole("textbox", { name: "Search workflows" }),
      "zzz",
    );
    expect(
      await within(picker).findByText("No workflows found."),
    ).toBeDefined();
    expect(within(picker).queryByText(words)).toBeNull();
  });

  it("doesn't say that there are none when it couldn't read them", async () => {
    let canAnswer = false;
    server.use(
      http.get("*/api/library/agents", () =>
        canAnswer
          ? undefined
          : HttpResponse.json({ detail: "Busy" }, { status: 500 }),
      ),
    );
    await openTab();
    const picker = await openPicker();
    const failure = await within(picker).findByRole("alert");
    expect(failure.textContent).toContain("Couldn't load these workflows.");
    expect(within(picker).queryByText(/of its own yet/)).toBeNull();

    canAnswer = true;
    await userEvent.click(
      within(failure).getByRole("button", { name: "Try again" }),
    );
    expect(await within(picker).findByText("SEO report")).toBeDefined();
  });

  it.each([
    [
      "Design",
      "Design's workflows",
      "from Design's own",
      "From Design's workflows",
    ],
    [
      "Customer research",
      "The team's workflows",
      "from Customer research's own",
      "From the team's workflows",
    ],
    // As its people typed it.
    ["acme", "acme's workflows", "from acme's own", "From acme's workflows"],
    [
      "Customer onboarding and renewals",
      "The team's workflows",
      "from the team's own",
      "From the team's workflows",
    ],
  ])("fits the name of %s", async (name, source, own, from) => {
    teamName = name;
    expert.workflows = [];
    const tab = await openTab();
    expect(
      await within(tab).findByText(`Add one from the Marketplace or ${own}.`),
    ).toBeDefined();
    const picker = await openPicker();
    expect(within(picker).getByRole("button", { name: source })).toBeDefined();
    expect((await within(picker).findAllByText(from)).length).toBe(2);
  });
});

describe("Removing a workflow from a team's expert", () => {
  it("asks first, then takes it off", async () => {
    const tab = await openTab();
    let question = await askToRemove("Search audit");
    expect(
      within(question).getByText(
        "Maria can no longer run it. Design keeps it.",
      ),
    ).toBeDefined();
    await userEvent.click(
      within(question).getByRole("button", { name: "Keep it" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(removed).toEqual([]);

    question = await askToRemove("Search audit");
    await userEvent.click(
      within(question).getByRole("button", { name: "Remove" }),
    );
    expect(await screen.findByText("“Search audit” was removed")).toBeDefined();
    expect(removed).toEqual(["w-audit"]);
    await waitFor(() =>
      expect(within(tab).queryByText("Search audit")).toBeNull(),
    );
    expect(within(tab).getByText("Content brief")).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("says why it couldn't, and the workflow stays", async () => {
    refusal = { status: 403, detail: "You can no longer manage this" };
    const tab = await openTab();
    const question = await askToRemove("Search audit");
    await userEvent.click(
      within(question).getByRole("button", { name: "Remove" }),
    );
    expect(
      await screen.findByText("Couldn't remove “Search audit”"),
    ).toBeDefined();
    expect(screen.getByText("You can no longer manage this")).toBeDefined();
    expect(within(tab).getByText("Search audit")).toBeDefined();
    expect(screen.queryByText(/was removed/)).toBeNull();
  });

  it("closes the question when somebody else removed it meanwhile", async () => {
    refusal = { status: 404, detail: "Workflow not found on this expert" };
    const tab = await openTab();
    const question = await askToRemove("Search audit");
    expert = { ...expert, workflows: [BRIEF] };
    await userEvent.click(
      within(question).getByRole("button", { name: "Remove" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(within(tab).queryByText("Search audit")).toBeNull(),
    );
    expect(removed).toEqual(["w-audit"]);
    // It is gone, as asked, though not by this press.
    expect(screen.queryByText(/Couldn't remove/)).toBeNull();
    expect(screen.queryByText(/was removed/)).toBeNull();
  });

  it.each([
    ["it is removed", 204],
    ["somebody else was faster", 404],
  ])("closes no question but its own: %s", async (_what, status) => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.delete(`${EXPERT_URL}/workflows/w-audit`, async () => {
        await held;
        expert = { ...expert, workflows: [BRIEF] };
        return status === 204
          ? new HttpResponse(null, { status })
          : HttpResponse.json({ detail: "Gone" }, { status });
      }),
    );
    try {
      const tab = await openTab();
      const first = await askToRemove("Search audit");
      await userEvent.click(
        within(first).getByRole("button", { name: "Remove" }),
      );
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

      await askToRemove("Content brief");
      answer();
      // The list is read again after the answer, so it has come by then.
      await waitFor(() =>
        expect(tab.textContent).not.toContain("Search audit"),
      );
      expect(
        screen.getByRole("dialog", {
          name: "Remove “Content brief” from Maria?",
        }),
      ).toBeDefined();
    } finally {
      // Whatever went wrong, nothing stays held.
      answer();
    }
  });

  it("leaves a question alone that was asked anew for the same workflow", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      // The list still has it: it is read again only later.
      http.delete(`${EXPERT_URL}/workflows/w-audit`, async () => {
        await held;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    try {
      await openTab();
      const first = await askToRemove("Search audit");
      await userEvent.click(
        within(first).getByRole("button", { name: "Remove" }),
      );
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

      await askToRemove("Search audit");
      answer();
      expect(
        await screen.findByText("“Search audit” was removed"),
      ).toBeDefined();
      expect(
        screen.getByRole("dialog", {
          name: "Remove “Search audit” from Maria?",
        }),
      ).toBeDefined();
    } finally {
      // Whatever went wrong, nothing stays held.
      answer();
    }
  });
});

describe("Who may change a team's expert's workflows", () => {
  it("offers a member nothing but to read them", async () => {
    permissions = MEMBER;
    const tab = await openTab();
    // Also one from the Marketplace, whose page every member of the team has.
    expect(
      (
        await within(tab).findByRole("link", { name: "Search audit" })
      ).getAttribute("href"),
    ).toBe(
      "/library/agents/library-audit?organizationId=org-acme&teamId=design",
    );
    expect(within(tab).queryAllByRole("button")).toEqual([]);
  });

  it("tells a member of an expert without any no way to add one", async () => {
    permissions = MEMBER;
    expert.workflows = [];
    const tab = await openTab();
    expect(await within(tab).findByText("No workflows yet")).toBeDefined();
    expect(within(tab).queryByText(/^Add one/)).toBeNull();
  });

  it.each(STOPPED)(
    "adds nothing and still removes once the plan is %s",
    async (state, reason) => {
      servePlan(state);
      const tab = await openTab();
      const off = await within(tab).findByTestId("read-only-reason");
      expect(
        within(off)
          .getByRole("button", { name: "Add a workflow" })
          .hasAttribute("disabled"),
      ).toBe(true);
      await userEvent.hover(off);
      expect((await screen.findByRole("tooltip")).textContent).toContain(
        reason,
      );

      const question = await askToRemove("Search audit");
      await userEvent.click(
        within(question).getByRole("button", { name: "Remove" }),
      );
      expect(
        await screen.findByText("“Search audit” was removed"),
      ).toBeDefined();
    },
  );
});

describe("What a team's expert should have come with", () => {
  beforeEach(() => {
    expert.setup_status = "failed";
    expert.setup_failures = ["Publish to Webflow", "Monday report"];
  });

  const WORDS =
    "Some of what Maria comes with could not be installed: Publish to Webflow, Monday report.";

  it("names what is missing, and tries again", async () => {
    server.use(
      http.post(`${TEAM_URL}/experts/hire`, () => {
        expert = { ...expert, setup_status: "ready", setup_failures: [] };
        return HttpResponse.json({ expert, permissions });
      }),
    );
    const tab = await openTab();
    const line = await within(tab).findByRole("alert");
    expect(within(line).getByText(WORDS)).toBeDefined();
    await userEvent.click(
      within(line).getByRole("button", { name: "Try again" }),
    );
    await waitFor(() => expect(within(tab).queryByRole("alert")).toBeNull());
  });

  it("only tells a member", async () => {
    permissions = MEMBER;
    const tab = await openTab();
    const line = await within(tab).findByRole("alert");
    expect(within(line).getByText(WORDS)).toBeDefined();
    expect(within(line).queryByRole("button")).toBeNull();
  });
});
