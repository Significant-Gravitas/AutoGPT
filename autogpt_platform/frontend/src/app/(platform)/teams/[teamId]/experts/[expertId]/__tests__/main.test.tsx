import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { forgetKeptSouls } from "@/services/experts/kept-souls";
import { useOrgTeamStore } from "@/services/org-team/store";
import { expectTypingKept } from "@/tests/integrations/typing";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { tabTitle } from "@/tests/integrations/tab-title";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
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
import TeamExpertNotFound from "../not-found";
import TeamExpertPage from "../page";

const EXPERT_URL = "*/api/orgs/org-acme/workspaces/design/experts/maria";
const TEAM_URL = "*/api/orgs/org-acme/workspaces/design";

const { push, replace, search } = vi.hoisted(() => ({
  push: vi.fn(),
  replace: vi.fn(),
  search: { value: "" },
}));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  notFound: () => {
    throw new Error("NEXT_NOT_FOUND");
  },
  useRouter: () => ({ push, prefetch: vi.fn(), replace }),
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

function renderPage(
  onUrlUpdate?: OnUrlUpdateFunction,
  queryClient?: QueryClient,
) {
  render(
    <NuqsTestingAdapter searchParams={search.value} onUrlUpdate={onUrlUpdate}>
      <Boundary>
        <TeamExpertPage />
      </Boundary>
      <Toaster />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

beforeEach(() => {
  openCompany();
  search.value = "";
  window.history.replaceState(null, "", "/teams/design/experts/maria");
  push.mockClear();
  replace.mockClear();
  expert = MARIA;
  permissions = MANAGER;
  status = 200;
  server.use(
    getGetV2ListOrganizationMembersMockHandler([
      {
        ...member("user-dana", "Dana Reed", false),
        is_owner: true,
        is_you: false,
      },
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
    http.get(`${EXPERT_URL}/routines`, () =>
      HttpResponse.json({ routines: [], permissions }),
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

afterEach(() => {
  forgetKeptSouls();
  leaveCompany();
  window.history.replaceState(null, "", "/");
});

describe("A team's expert's page", () => {
  it("says whose expert it is and what it may spend", async () => {
    renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
    const team = screen.getByRole("link", { name: "Design's expert" });
    expect(team.getAttribute("href")).toBe("/teams/design?tab=experts");
    expect(screen.getByText("· 5 members")).toBeDefined();
    expect(tabTitle()).toBe("Experts · Acme – AutoGPT Platform");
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
      "Routines",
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

  it("says of each limit that there is none", async () => {
    expert = {
      ...MARIA,
      budgets: {
        weekly: null,
        daily: null,
        five_hour: null,
        approval_threshold: null,
      },
    };
    search.value = "?tab=limits";
    renderPage();
    const limits = await screen.findByRole("region", { name: "Limits" });
    expect(
      within(limits)
        .getAllByRole("definition")
        .map((value) => value.textContent),
    ).toEqual(["No limit", "No limit", "No limit", "Never"]);
    expect(
      within(screen.getByRole("region", { name: "Maria budget" })).getByText(
        "No limit",
      ),
    ).toBeDefined();
  });

  it("doesn't take limits it wasn't sent for none", async () => {
    expert = { ...MARIA, budgets: null };
    search.value = "?tab=limits";
    renderPage();
    const limits = await screen.findByRole("region", { name: "Limits" });
    expect(
      within(limits).getByText("Couldn't load Maria's limits."),
    ).toBeDefined();
  });

  it("says that there are no workflows, without counting them", async () => {
    expert = { ...MARIA, workflows: [] };
    search.value = "?tab=workflows";
    renderPage();
    const tab = await screen.findByRole("region", { name: "Workflows" });
    expect(within(tab).getByText("No workflows yet")).toBeDefined();
    expect(within(tab).queryByText("0")).toBeNull();
  });

  it("opens the Overview for a tab that isn't there", async () => {
    search.value = "?tab=runs";
    renderPage();
    const tab = await screen.findByRole("tab", { name: "Overview" });
    expect(tab.getAttribute("aria-selected")).toBe("true");
  });

  it("marks a paused expert", async () => {
    expert = { ...MARIA, paused_at: new Date("2026-12-28T00:00:00Z") };
    renderPage();
    expect(await screen.findByText("Paused")).toBeDefined();
  });

  it("pauses, then offers to resume", async () => {
    server.use(
      http.post(`${EXPERT_URL}/pause`, () => {
        expert = { ...MARIA, paused_at: new Date("2026-12-29T00:00:00Z") };
        return HttpResponse.json({ expert, permissions });
      }),
    );
    renderPage();
    await userEvent.click(await screen.findByRole("button", { name: "Pause" }));
    expect(await screen.findByText("Maria is paused")).toBeDefined();
    expect(screen.getByText("Work already running goes on.")).toBeDefined();
    expect(await screen.findByRole("button", { name: "Resume" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Pause" })).toBeNull();
  });

  it.each([
    ["Experts", "team_admin" as const, "/experts"],
    ["the team, from outside it", "view" as const, "/teams/design?tab=experts"],
  ])("goes back to %s after firing", async (_, access, href) => {
    permissions = { ...MANAGER, access, can_manage: access !== "view" };
    let reads = 0;
    server.use(
      http.get(EXPERT_URL, () => {
        reads += 1;
        return status === 200
          ? HttpResponse.json({ expert, permissions })
          : HttpResponse.json({ detail: "Expert not found" }, { status });
      }),
      http.delete(EXPERT_URL, () => {
        status = 404;
        return new HttpResponse(null, { status: 204 });
      }),
      http.get(`${EXPERT_URL}/routines`, () =>
        HttpResponse.json({ routines: [], permissions }),
      ),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Fire Maria" }),
    );
    const confirm = await screen.findByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);
    await waitFor(() => expect(push).toHaveBeenCalledWith(href));
    // It isn't read again, and doesn't turn into "not found" on the way.
    expect(reads).toBe(1);
    expect(screen.queryByText("Not found")).toBeNull();
  });

  it("goes back after firing though a late save had the page replaced", async () => {
    let answer = () => {};
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    server.use(
      http.delete(EXPERT_URL, async () => {
        status = 404;
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return new HttpResponse(null, { status: 204 });
      }),
      http.get(`${EXPERT_URL}/routines`, () =>
        HttpResponse.json({ routines: [], permissions }),
      ),
    );
    onTestFinished(() => answer());
    renderPage(undefined, queryClient);
    await userEvent.click(
      await screen.findByRole("button", { name: "Fire Maria" }),
    );
    const confirm = await screen.findByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);
    await waitFor(() => expect(status).toBe(404));
    // As the end of a save of its Soul or its picture does.
    await act(() => queryClient.invalidateQueries());
    expect(await screen.findByText("Not found")).toBeDefined();

    answer();
    await waitFor(() => expect(push).toHaveBeenCalledWith("/experts"));
    expect(await screen.findByText("Maria was fired")).toBeDefined();
  });

  it("doesn't bring back somebody who left while it fired", async () => {
    let answer = () => {};
    server.use(
      http.delete(EXPERT_URL, async () => {
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return new HttpResponse(null, { status: 204 });
      }),
      http.get(`${EXPERT_URL}/routines`, () =>
        HttpResponse.json({ routines: [], permissions }),
      ),
    );
    onTestFinished(() => answer());
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Fire Maria" }),
    );
    const confirm = await screen.findByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);

    window.history.replaceState(null, "", "/home");
    answer();
    expect(await screen.findByText("Maria was fired")).toBeDefined();
    expect(push).not.toHaveBeenCalled();
  });

  it("fires nobody while a pause is on its way", async () => {
    let answer = () => {};
    server.use(
      http.post(`${EXPERT_URL}/pause`, async () => {
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        expert = { ...MARIA, paused_at: new Date("2026-12-29T00:00:00Z") };
        return HttpResponse.json({ expert, permissions });
      }),
    );
    onTestFinished(() => answer());
    renderPage();
    const fire = await screen.findByRole("button", { name: "Fire Maria" });
    await userEvent.click(screen.getByRole("button", { name: "Pause" }));
    await waitFor(() => expect(fire.hasAttribute("disabled")).toBe(true));

    answer();
    expect(await screen.findByRole("button", { name: "Resume" })).toBeDefined();
    await waitFor(() => expect(fire.hasAttribute("disabled")).toBe(false));
  });

  it("saves the Soul, and closes it", async () => {
    expert = { ...MARIA, identity: "You find pages that should rank." };
    const saved: unknown[] = [];
    server.use(
      http.patch(`${EXPERT_URL}/profile`, async ({ request }) => {
        saved.push(await request.json());
        return HttpResponse.json({ expert, permissions });
      }),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    await userEvent.click(screen.getByRole("button", { name: "Save Soul" }));

    expect(await screen.findByText("Soul saved")).toBeDefined();
    expect(saved).toEqual([
      {
        name: "Maria",
        identity: "You find pages that should rank.",
        voice_preferences: "Crisp.",
        boundaries: "",
      },
    ]);
    await waitFor(() => expect(screen.queryByLabelText("Voice")).toBeNull());
  });

  it("keeps an open Soul, and what was typed, when it is asked for again", async () => {
    renderPage();
    const edit = await screen.findByRole("button", { name: "Edit Soul" });
    await userEvent.click(edit);
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    // Closed by the first press, it would come back empty with the second.
    await userEvent.click(edit);
    await userEvent.click(edit);
    expect(screen.getByLabelText<HTMLTextAreaElement>("Voice").value).toBe(
      "Crisp.",
    );
  });

  it("keeps text in the Soul that isn't saved until it is cancelled", async () => {
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Edit Soul. Your changes aren't saved yet.",
      }),
    );
    const voice = () => screen.getByLabelText<HTMLTextAreaElement>("Voice");
    expect(voice().value).toBe("Crisp.");
    expect(
      screen.getByText("Your changes are still here. They aren't saved yet."),
    ).toBeDefined();

    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    expect(voice().value).toBe("");
  });

  describe("a Soul that somebody else saves meanwhile", () => {
    const CHANGED =
      "Maria's Soul has changed since you wrote this. Save Soul puts your text in its place. Cancel throws your text away.";
    const voice = () => screen.getByLabelText<HTMLTextAreaElement>("Voice");
    const press = async (name: string | RegExp) =>
      userEvent.click(await screen.findByRole("button", { name }));

    beforeEach(() => {
      expert = { ...MARIA, identity: "You find pages that should rank." };
      server.use(
        http.patch(`${EXPERT_URL}/profile`, async ({ request }) => {
          const { voice_preferences } =
            (await request.json()) as ExpertSoulUpdate;
          expert = { ...expert, voice_preferences: voice_preferences.trim() };
          return HttpResponse.json({ expert, permissions });
        }),
      );
    });

    async function leaveTextWaiting() {
      renderPage();
      await press("Edit Soul");
      await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
      await press("Close Soul panel");
      expert = { ...expert, voice_preferences: "Warm." };
    }

    it("is named over the waiting text, which cancelling throws away", async () => {
      await leaveTextWaiting();
      await press(/^Edit Soul/);
      expect(await screen.findByText(CHANGED)).toBeDefined();
      expect(screen.queryByText(/^Your changes are still here/)).toBeNull();
      expect(voice().value).toBe("Crisp.");

      await press("Cancel");
      await waitFor(() => expect(screen.queryByLabelText("Voice")).toBeNull());
      await press("Edit Soul");
      expect(voice().value).toBe("Warm.");
      expect(screen.queryByText(CHANGED)).toBeNull();
    });

    it("leaves the fields and the caret alone when it is named while typing", async () => {
      renderPage();
      const edit = await screen.findByRole("button", { name: "Edit Soul" });
      let answer = () => {};
      const isHeld = new Promise<void>((resolve) => {
        answer = resolve;
      });
      onTestFinished(() => answer());
      server.use(
        http.get(EXPERT_URL, async () => {
          await isHeld;
          return HttpResponse.json({
            expert: { ...expert, voice_preferences: "Warm." },
            permissions,
          });
        }),
      );
      await userEvent.click(edit);
      const field = voice();
      await userEvent.type(field, "Crisp.");
      field.setSelectionRange(2, 2);
      answer();
      expect(await screen.findByText(CHANGED)).toBeDefined();

      expect(voice()).toBe(field);
      expect(document.activeElement).toBe(field);
      expect(field.value).toBe("Crisp.");
      expect([field.selectionStart, field.selectionEnd]).toEqual([2, 2]);
      await userEvent.keyboard("aft-c");
      expect(field.value).toBe("Craft-cisp.");
      expect(field.selectionStart).toBe(7);
    });

    it("gives way to the waiting text once that is saved", async () => {
      await leaveTextWaiting();
      await press(/^Edit Soul/);
      await screen.findByText(CHANGED);
      await press("Save Soul");
      expect(await screen.findByText("Soul saved")).toBeDefined();
      expect(expert.voice_preferences).toBe("Crisp.");
      expect(
        await screen.findByRole("button", { name: "Edit Soul" }),
      ).toBeDefined();
    });

    it("is still known when the panel can't read the expert again", async () => {
      const sent: unknown[] = [];
      server.use(
        http.patch(`${EXPERT_URL}/profile`, async ({ request }) => {
          sent.push(await request.json());
          return HttpResponse.json({ expert, permissions });
        }),
      );
      renderPage();
      const edit = await screen.findByRole("button", { name: "Edit Soul" });
      expert = { ...expert, boundaries: "Ask before you publish." };
      await userEvent.click(edit);
      const boundaries = () =>
        screen.getByLabelText<HTMLTextAreaElement>("Boundaries").value;
      await waitFor(() => expect(boundaries()).toBe("Ask before you publish."));
      await press("Close Soul panel");

      status = 500;
      await press("Edit Soul");
      await userEvent.type(voice(), "Crisp.");
      await press("Save Soul");
      await waitFor(() => expect(sent).toHaveLength(1));
      expect(sent[0]).toMatchObject({
        voice_preferences: "Crisp.",
        boundaries: "Ask before you publish.",
      });
    });

    it("stands beside the waiting text when it is another field", async () => {
      const sent: unknown[] = [];
      server.use(
        http.patch(`${EXPERT_URL}/profile`, async ({ request }) => {
          sent.push(await request.json());
          return HttpResponse.json({ expert, permissions });
        }),
      );
      await leaveTextWaiting();
      expert = {
        ...expert,
        voice_preferences: "",
        boundaries: "Ask before you publish.",
      };
      await press(/^Edit Soul/);
      await waitFor(() =>
        expect(
          screen.getByLabelText<HTMLTextAreaElement>("Boundaries").value,
        ).toBe("Ask before you publish."),
      );
      expect(voice().value).toBe("Crisp.");
      expect(screen.queryByText(CHANGED)).toBeNull();
      await press("Save Soul");
      await screen.findByText("Soul saved");
      expect(sent).toEqual([
        expect.objectContaining({
          voice_preferences: "Crisp.",
          boundaries: "Ask before you publish.",
        }),
      ]);
    });

    it("shows in the fields while nothing was typed", async () => {
      renderPage();
      const edit = await screen.findByRole("button", { name: "Edit Soul" });
      expert = { ...expert, voice_preferences: "Warm." };
      await userEvent.click(edit);
      await waitFor(() => expect(voice().value).toBe("Warm."));
    });

    it("isn't the person's own save, with more typed during it", async () => {
      renderPage();
      await press("Edit Soul");
      const field = await screen.findByLabelText("Voice");
      // The server saves it without the space.
      await userEvent.type(field, "Crisp. ");
      let answer = () => {};
      const isHeld = new Promise<void>((resolve) => {
        answer = resolve;
      });
      onTestFinished(() => answer());
      const seen = new Set<string>();
      const observer = new MutationObserver(() => {
        if (screen.queryByText(CHANGED)) seen.add("changed");
      });
      observer.observe(document.body, { childList: true, subtree: true });
      onTestFinished(() => observer.disconnect());
      server.use(
        http.patch(`${EXPERT_URL}/profile`, async () => {
          await isHeld;
          expert = { ...expert, voice_preferences: "Crisp." };
          return HttpResponse.json({ expert, permissions });
        }),
      );
      await press("Save Soul");
      await userEvent.type(field, "Short.");
      answer();
      expect(await screen.findByText("Soul saved")).toBeDefined();
      expect(voice().value).toBe("Crisp. Short.");
      expect([...seen]).toEqual([]);

      // From here on it is.
      expert = { ...expert, voice_preferences: "Warm." };
      await press("Close Soul panel");
      await press(/^Edit Soul/);
      expect(await screen.findByText(CHANGED)).toBeDefined();
    });
  });

  it.each([
    ["what was there before", "with the panel left open", "Old.", false],
    ["what was there before", "in a panel opened since", "Old.", true],
    ["something else", "with the panel left open", "Newer.", false],
    ["something else", "in a panel opened since", "Newer.", true],
  ])(
    "keeps %s when it is typed during a save, %s",
    async (_, _panel, typed, isOpenedAnew) => {
      expert = { ...MARIA, identity: "Old.", voice_preferences: "Old." };
      let answer = () => {};
      const isHeld = new Promise<void>((resolve) => {
        answer = resolve;
      });
      onTestFinished(() => answer());
      server.use(
        http.patch(`${EXPERT_URL}/profile`, async () => {
          await isHeld;
          expert = { ...expert, voice_preferences: "New." };
          return HttpResponse.json({ expert, permissions });
        }),
      );
      const voice = () => screen.getByLabelText<HTMLTextAreaElement>("Voice");
      const press = async (name: string | RegExp) =>
        userEvent.click(await screen.findByRole("button", { name }));
      const write = (value: string) =>
        fireEvent.change(voice(), { target: { value } });

      renderPage();
      await press("Edit Soul");
      write("New.");
      await press("Save Soul");
      if (isOpenedAnew) {
        await press("Close Soul panel");
        await press(/^Edit Soul/);
      }
      write(typed);
      answer();
      await screen.findByText("Soul saved");
      await press("Close Soul panel");
      await press("Edit Soul. Your changes aren't saved yet.");
      expect(voice().value).toBe(typed);
    },
  );

  it("has nothing waiting once the page reads that the server has the text", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    renderPage(undefined, queryClient);
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    await waitFor(() => expect(screen.queryByLabelText("Voice")).toBeNull());
    await screen.findByRole("button", { name: /aren't saved yet/ });
    expert = { ...expert, voice_preferences: "Crisp." };
    await act(() => queryClient.refetchQueries());
    expect(
      await screen.findByRole("button", { name: "Edit Soul" }),
    ).toBeDefined();
  });

  it("keeps the caret in the middle of a text", async () => {
    expert = { ...MARIA, voice_preferences: "Plain words." };
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    const voice = screen.getByLabelText<HTMLTextAreaElement>("Voice");
    await expectTypingKept(voice, "short ", 6);
  });

  it("has nothing waiting when that save fails", async () => {
    expert = { ...MARIA, identity: "Old.", voice_preferences: "Old." };
    let answer = () => {};
    const isHeld = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    server.use(
      http.patch(`${EXPERT_URL}/profile`, async () => {
        await isHeld;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    renderPage();
    const edit = await screen.findByRole("button", { name: "Edit Soul" });
    await userEvent.click(edit);
    const voice = await screen.findByLabelText("Voice");
    fireEvent.change(voice, { target: { value: "New." } });
    await userEvent.click(screen.getByRole("button", { name: "Save Soul" }));
    fireEvent.change(voice, { target: { value: "Old." } });
    answer();
    await screen.findByText("Couldn't save Soul");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    expect(
      await screen.findByRole("button", { name: "Edit Soul" }),
    ).toBeDefined();
  });

  it("leaves the keyboard on the button that opens the waiting text", async () => {
    renderPage();
    const edit = await screen.findByRole("button", { name: "Edit Soul" });
    await userEvent.click(edit);
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    const waiting = await screen.findByRole("button", {
      name: "Edit Soul. Your changes aren't saved yet.",
    });
    waiting.focus();
    await userEvent.keyboard("{Enter}");
    expect(await screen.findByLabelText("Voice")).toBeDefined();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Edit Soul" }),
    );
  });

  it("opens the Soul anew while the last one still slides away", async () => {
    expert = { ...MARIA, identity: "You find pages that should rank." };
    renderPage();
    const edit = await screen.findByRole("button", { name: "Edit Soul" });
    await userEvent.click(edit);
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.click(edit);
    // Not the form that was closed: its save would close this one.
    expect(screen.getByLabelText<HTMLTextAreaElement>("Voice").value).toBe("");
  });

  it("keeps the edits of a Soul that couldn't be saved", async () => {
    expert = { ...MARIA, identity: "You find pages that should rank." };
    server.use(
      http.patch(`${EXPERT_URL}/profile`, () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Soul" }),
    );
    await userEvent.type(await screen.findByLabelText("Voice"), "Crisp.");
    await userEvent.click(screen.getByRole("button", { name: "Save Soul" }));

    expect(await screen.findByText("Couldn't save Soul")).toBeDefined();
    expect(
      screen.getByText("Your edits are still here. Please try again."),
    ).toBeDefined();
    expect(screen.getByLabelText<HTMLTextAreaElement>("Voice").value).toBe(
      "Crisp.",
    );
  });

  it("resumes a paused expert", async () => {
    expert = { ...MARIA, paused_at: new Date("2026-12-29T00:00:00Z") };
    server.use(
      http.post(`${EXPERT_URL}/resume`, () => {
        expert = MARIA;
        return HttpResponse.json({ expert, permissions });
      }),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Resume" }),
    );
    expect(await screen.findByRole("button", { name: "Pause" })).toBeDefined();
    expect(screen.queryByText("Paused")).toBeNull();
  });

  it("keeps the choice of a picture open when it couldn't be saved", async () => {
    server.use(
      http.patch(`${EXPERT_URL}/avatar`, () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Change Maria's appearance" }),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Another picture" }),
    );
    const use = within(dialog).getByRole("button", { name: "Use this avatar" });
    await userEvent.click(use);
    expect(await screen.findByText("Could not update avatar")).toBeDefined();
    expect(screen.getByRole("dialog")).toBe(dialog);
    // The picked picture can be tried again.
    await waitFor(() => expect(use.hasAttribute("disabled")).toBe(false));
  });

  it("gives the expert another of our own pictures", async () => {
    const saved: unknown[] = [];
    server.use(
      http.patch(`${EXPERT_URL}/avatar`, async ({ request }) => {
        saved.push(await request.json());
        return HttpResponse.json({ expert, permissions });
      }),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Change Maria's appearance" }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(
        "A team's expert uses one of our pictures, so everyone in Design sees the same face.",
      ),
    ).toBeDefined();
    expect(within(dialog).queryByText(/upload/i)).toBeNull();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Another picture" }),
    );
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Use this avatar" }),
    );
    await waitFor(() =>
      expect(saved).toEqual([
        { avatar_url: expect.stringMatching(/^\/autogpt-characters\//) },
      ]),
    );
    expect(await screen.findByText("Avatar updated")).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("lets a member read the Soul, and press nothing else", async () => {
    expert = { ...MARIA, identity: "You find pages that should rank." };
    permissions = {
      ...MANAGER,
      access: "team_member",
      can_manage: false,
      can_stop: false,
    };
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Read Maria's Soul" }),
    );
    expect(
      await screen.findByText("You find pages that should rank."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Save Soul" })).toBeNull();
    for (const name of [
      "Edit Soul",
      "Pause",
      "Fire Maria",
      "Change Maria's appearance",
    ]) {
      expect(screen.queryByRole("button", { name })).toBeNull();
    }
  });

  it.each([
    [
      "the owner",
      true,
      null,
      "You're not in Design, so you can pause or fire its experts and nothing more.",
      "A pause stops Maria for everyone in Design. Work already running goes on. Nadia Rahman can resume Maria.",
    ],
    [
      "the owner, of a paused expert",
      true,
      new Date("2026-12-29T00:00:00Z"),
      "You're not in Design, so you can pause or fire its experts and nothing more.",
      "Maria is paused. Nadia Rahman can resume Maria.",
    ],
    [
      "anybody else",
      false,
      null,
      "Join Design to see what Maria does.",
      "Open Design",
    ],
  ])(
    "tells somebody outside the team what they may do: %s",
    async (_, canStop, paused_at, title, detail) => {
      expert = { ...MARIA, budgets: null, paused_at };
      permissions = {
        ...MANAGER,
        access: "view",
        can_manage: false,
        can_stop: canStop,
      };
      renderPage();
      expect(await screen.findByText(title)).toBeDefined();
      expect(await screen.findByText(detail)).toBeDefined();
      expect(
        screen.queryAllByRole("button", { name: "Fire Maria" }),
      ).toHaveLength(canStop ? 1 : 0);
      expect(screen.queryAllByRole("button", { name: "Pause" })).toHaveLength(
        canStop && !paused_at ? 1 : 0,
      );
      expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    },
  );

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

  it("leads back from an expert that isn't found", () => {
    render(<TeamExpertNotFound />);
    expect(
      screen.getByRole("heading", { name: "Expert not found" }),
    ).toBeDefined();
    expect(tabTitle()).toBe("Experts · Acme – AutoGPT Platform");
    expect(
      screen
        .getByRole("link", { name: "Back to Experts" })
        .getAttribute("href"),
    ).toBe("/experts");
  });

  it("says where the team is when it is another organization's", async () => {
    const [acme] = useOrgTeamStore.getState().orgs;
    useOrgTeamStore.setState({
      orgs: [acme, { ...acme, id: "org-north", name: "Northwind" }],
    });
    status = 404;
    search.value = "tab=workflows";
    server.use(
      http.get(TEAM_URL, () =>
        HttpResponse.json({ detail: "Team not found" }, { status: 404 }),
      ),
      http.get("*/api/orgs/org-north/workspaces", () =>
        HttpResponse.json([
          {
            id: "design",
            name: "Design",
            slug: null,
            description: null,
            is_default: false,
            join_policy: "OPEN",
            org_id: "org-north",
            member_count: 3,
            created_at: "2025-10-01T00:00:00Z",
          },
        ]),
      ),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Switch to Northwind and open Design",
      }),
    );
    await waitFor(() =>
      expect(replace).toHaveBeenCalledWith(
        "/teams/design/experts/maria?tab=workflows",
      ),
    );
  });

  it("tries again when the team couldn't be read, before it isn't found", async () => {
    status = 404;
    let isTeamRead = false;
    server.use(
      http.get(TEAM_URL, () =>
        isTeamRead
          ? undefined
          : HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    renderPage();
    const retry = await screen.findByRole("button", { name: "Try Again" });
    expect(screen.queryByText("Not found")).toBeNull();
    isTeamRead = true;
    await userEvent.click(retry);
    expect(await screen.findByText("Not found")).toBeDefined();
  });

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
    const retry = await screen.findByRole("button", { name: "Try Again" });
    status = 200;
    await userEvent.click(retry);
    expect(
      await screen.findByRole("heading", { level: 1, name: "Maria" }),
    ).toBeDefined();
  });
});
