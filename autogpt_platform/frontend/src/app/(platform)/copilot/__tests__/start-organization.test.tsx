import { webcrypto } from "node:crypto";

import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import {
  getGetV2GetPersonalOrganizationContextMockHandler,
  getGetV2ListUserOrganizationsMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { DefaultOrgResponse } from "@/app/api/__generated__/models/defaultOrgResponse";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import {
  START_ORGANIZATION,
  START_ORGANIZATION_HREF,
  START_ORGANIZATION_PARAM,
} from "@/components/contextual/StartOrganization/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  normalizeWhitespace,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import HomePage from "../../home/page";
import { CopilotPage } from "../CopilotPage";

const router = vi.hoisted(() => ({
  push: vi.fn(),
  replace: vi.fn(),
  prefetch: vi.fn(),
}));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));
vi.mock("../CopilotChatHost", () => ({
  CopilotChatHost: () => <div data-testid="chat" />,
}));
vi.mock("../components/NotificationBanner/NotificationBanner", () => ({
  NotificationBanner: () => <div>Turn on notifications</div>,
}));
vi.mock("../components/CopilotModals/CopilotModals", () => ({
  CopilotModals: () => null,
}));
vi.mock("../components/FileDropZone/FileDropZone", () => ({
  FileDropZone: ({ children }: { children: ReactNode }) => (
    <div>{children}</div>
  ),
}));
// Its two retries take their time; a test about their end says it itself.
const payment = vi.hoisted(() => ({
  current: null as null | Record<string, boolean>,
}));
vi.mock("@/hooks/usePlatformPayment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/hooks/usePlatformPayment")>();
  return {
    usePlatformPayment: () => {
      const answer = actual.usePlatformPayment();
      return payment.current ?? answer;
    },
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: {
      id: "user-nora",
      email: "nora@acme.com",
      user_metadata: { name: "Nora Owner" },
    },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

const TERMS = {
  tier: "BUSINESS",
  seats: 15,
  ends_at: new Date("2027-07-01T00:00:00Z"),
  credits: 250_000,
  version: "as-shown",
} as const;

const LATER = new Date("2028-01-01T00:00:00Z");

const PLAN_CHANGED =
  "Your team plan changed while this page was open, so nothing was created. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.";

const PLAN_CHANGED_MEANWHILE =
  "Your team plan changed while this page was open. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.";

const NOTHING: DefaultOrgResponse = {
  id: "org-nora",
  name: "Nora",
  slug: "nora",
  avatar_url: null,
  description: null,
  is_personal: true,
  member_count: 1,
  created_at: new Date("2026-01-01T00:00:00Z"),
  default_team: null,
  can_create_organization: true,
  covering_org_id: null,
  team_plan_ready: false,
  team_plan_waiting: false,
  team_plan_organization_name: null,
  team_plan_about: null,
  team_plan_terms: null,
};
const READY: DefaultOrgResponse = {
  ...NOTHING,
  team_plan_ready: true,
  team_plan_terms: TERMS,
};

const ACME: OrgResponse = {
  ...NOTHING,
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  is_personal: false,
};

const UNCHECKED =
  "We couldn't check whether your organization was created. Check your connection and try again.";

const UNREAD: DefaultOrgResponse = { ...NOTHING, team_plan_ready: null };

const NORTHWIND: UserInvitationResponse = {
  id: "inv-northwind",
  org_id: "org-northwind",
  org_name: "Northwind",
  org_slug: "northwind",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-29T17:00:00Z"),
  created_at: new Date("2026-12-21T12:00:00Z"),
};

let context: DefaultOrgResponse;
let invitations: UserInvitationResponse[];
let organizations: OrgResponse[];
let sent: Record<string, unknown>[];
let isPaymentEnabled: boolean;
const asked = new Set<string>();

function mockCreating(
  refuse?: (body: Record<string, unknown>) => Response | undefined,
) {
  server.use(
    http.post("/api/proxy/api/orgs", async ({ request }) => {
      const body = (await request.json()) as Record<string, unknown>;
      sent.push(body);
      return (
        refuse?.(body) ??
        HttpResponse.json({
          ...NOTHING,
          id: "org-new",
          name: body.name,
          slug: body.slug,
          is_personal: false,
        })
      );
    }),
  );
}

/** Holds the answer to creating back, until the test lets it come. */
function holdCreating() {
  let finish = () => {};
  const creating = new Promise<void>((resolve) => {
    finish = resolve;
  });
  onTestFinished(() => finish());
  // It returns nothing, so that `mockCreating` answers.
  server.use(http.post("/api/proxy/api/orgs", () => creating));
  return finish;
}

function refusal(status: number, detail: string) {
  return HttpResponse.json({ detail }, { status });
}

/** What the account menu's row does. */
function StartAgain() {
  const [, setParam] = useQueryState(START_ORGANIZATION_PARAM);
  return (
    <button onClick={() => void setParam(START_ORGANIZATION)}>
      Start again
    </button>
  );
}

function openHome(href = "/home", queryClient?: QueryClient) {
  return render(
    <NuqsTestingAdapter hasMemory searchParams={href.split("?")[1] ?? ""}>
      <StartAgain />
      <CopilotPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

function retriesAtOnce() {
  return new QueryClient({ defaultOptions: { queries: { retryDelay: 0 } } });
}

/** Holds the answer about invitations back, until the test gives it. */
function holdInvitations() {
  let answer = (_: UserInvitationResponse[]) => {};
  const late = new Promise<UserInvitationResponse[]>((resolve) => {
    answer = resolve;
  });
  onTestFinished(() => answer([]));
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => late),
  );
  return answer;
}

/** Everything else the dialog waits for has been asked and answered. */
function allButInvitations(queryClient: QueryClient) {
  return waitFor(() => {
    expect([...asked]).toEqual(expect.arrayContaining(["plan", "payment"]));
    expect(queryClient.isFetching()).toBe(1);
  });
}

async function openDialog(name: string) {
  openHome(START_ORGANIZATION_HREF);
  return screen.findByRole("dialog", { name });
}

function press(container: HTMLElement, name: string) {
  return userEvent.click(within(container).getByRole("button", { name }));
}

function nameField(dialog: HTMLElement) {
  return within(dialog).getByLabelText<HTMLInputElement>("Organization name");
}

beforeEach(() => {
  // A plan's day leaves out the year while it is this one.
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-22T17:00:00Z"),
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  router.push.mockClear();
  router.replace.mockClear();
  context = READY;
  invitations = [];
  organizations = [NOTHING];
  sent = [];
  isPaymentEnabled = true;
  asked.clear();
  payment.current = null;
  useOrgTeamStore.setState({
    ...useOrgTeamStore.getInitialState(),
    activeOrgID: NOTHING.id,
    isLoaded: true,
    isOrgOpen: true,
  });
  server.use(
    getGetV2GetPersonalOrganizationContextMockHandler(() => {
      asked.add("plan");
      return context;
    }),
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => invitations),
    getGetV2ListUserOrganizationsMockHandler(() => organizations),
    getGetPlatformConfigMockHandler(() => {
      asked.add("payment");
      return { payment_enabled: isPaymentEnabled };
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

describe("Home's bar for a team plan", () => {
  it("says the plan is ready and opens the dialog", async () => {
    openHome();

    expect(
      await screen.findByText(
        "Your team plan is ready. Create your organization to start using it.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("Turn on notifications")).toBeNull();
    await userEvent.click(
      screen.getByRole("button", { name: "Create organization" }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Your team plan is ready" }),
    ).toBeDefined();
  });

  it("names the company AutoGPT named", async () => {
    context = { ...READY, team_plan_organization_name: "Acme" };
    openHome();

    expect(
      await screen.findByText(
        "Your team plan for Acme is ready. Create Acme to start using it.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Create Acme" })).toBeDefined();
  });

  it("comes after an invitation, and before notifications", async () => {
    invitations = [NORTHWIND];
    openHome();
    await userEvent.click(
      await screen.findByRole("button", { name: "Hide invitation" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Hide team plan" }),
    );

    expect(await screen.findByText("Turn on notifications")).toBeDefined();
  });

  it("stays hidden on this device until the plan is another one", async () => {
    const first = openHome();
    await userEvent.click(
      await screen.findByRole("button", { name: "Hide team plan" }),
    );
    first.unmount();
    const second = openHome();
    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    second.unmount();

    context = { ...READY, team_plan_terms: { ...TERMS, seats: 20 } };
    openHome();
    expect(await screen.findByText(/^Your team plan is ready/)).toBeDefined();
  });

  it.each([[false], [null]])(
    "says nothing when the server answers %s",
    async (team_plan_ready) => {
      context = { ...NOTHING, team_plan_ready };
      openHome();

      expect(await screen.findByText("Turn on notifications")).toBeDefined();
    },
  );

  it("leaves the usual bar when the plan can't be read, after one question", async () => {
    let asked = 0;
    server.use(
      http.get("/api/proxy/api/orgs/default", () => {
        asked += 1;
        return refusal(500, "Down");
      }),
    );
    openHome();

    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    expect(asked).toBe(1);
  });
});

describe("starting an organization with the plan that waits", () => {
  it("shows what the plan gives, then names it, creates it and opens it", async () => {
    mockCreating();
    const dialog = await openDialog("Your team plan is ready");
    const words = normalizeWhitespace(dialog);

    expect(words).toContain("PlanTeam plan");
    expect(words).toContain("Seats15, one is yours");
    expect(words).toContain("Last dayJun 30, 2027");
    expect(words).toContain("OwnerYou");
    expect(words).not.toContain("Credits");
    expect(
      within(dialog).getByRole("button", { name: "Create organization" }),
    ).toBeDefined();

    await expectTypingKept(nameField(dialog), "Acme Inc.");
    await userEvent.type(
      within(dialog).getByLabelText("About Acme Inc. (optional)"),
      "Makes anvils.",
    );
    await press(dialog, "Create Acme Inc.");

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(sent).toEqual([
      {
        name: "Acme Inc.",
        slug: "acme-inc",
        description: "Makes anvils.",
        for_team_plan: true,
        team_plan_version: "as-shown",
      },
    ]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-new");
  });

  it.each([
    ["with the plan", true, "Your team plan is ready"],
    ["without payments", false, "Create organization"],
  ])(
    "is done with the dialog once it is created %s, though the address still asks for it",
    async (_, isEnabled, name) => {
      isPaymentEnabled = isEnabled;
      if (!isEnabled) context = NOTHING;
      mockCreating();
      render(
        <NuqsTestingAdapter
          hasMemory
          searchParams={START_ORGANIZATION_HREF.split("?")[1]}
        >
          <HomePage />
        </NuqsTestingAdapter>,
      );
      const dialog = await screen.findByRole("dialog", { name });
      await userEvent.type(nameField(dialog), "Acme");
      // The plan goes with its organization.
      context = NOTHING;
      await press(dialog, "Create Acme");

      await waitFor(() =>
        expect(useOrgTeamStore.getState().activeOrgID).toBe("org-new"),
      );
      // Home is built anew for the organization, and asks what waits.
      expect(await screen.findByText("Turn on notifications")).toBeDefined();
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(sent).toHaveLength(1);
    },
  );

  it("leaves out the last day of a plan that runs on", async () => {
    context = { ...READY, team_plan_terms: { ...TERMS, ends_at: null } };
    const dialog = await openDialog("Your team plan is ready");

    expect(normalizeWhitespace(dialog)).not.toContain("Last day");
  });

  it("says it in a sentence when the numbers can't be read", async () => {
    context = { ...READY, team_plan_terms: null };
    const dialog = await openDialog("Your team plan is ready");

    expect(
      await within(dialog).findByText(/^The plan and seats are set up/),
    ).toBeDefined();
  });

  it("keeps the name AutoGPT set, and what it wrote", async () => {
    mockCreating();
    context = {
      ...READY,
      team_plan_organization_name: "Acme",
      team_plan_about: "Makes anvils.",
    };
    const dialog = await openDialog("Your team plan is ready");

    expect(within(dialog).queryByLabelText("Organization name")).toBeNull();
    expect(
      within(dialog).getByText(
        "AutoGPT set this name. You can rename it afterwards.",
      ),
    ).toBeDefined();
    const about = within(dialog).getByLabelText<HTMLTextAreaElement>(
      "About Acme (optional)",
    );
    expect(about.value).toBe("Makes anvils.");
    await userEvent.clear(about);
    await press(dialog, "Create Acme");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ name: "Acme", description: "" });
  });

  it("tries the next address when one is taken, without a word", async () => {
    mockCreating(({ slug }) =>
      slug === "acme" || slug === "acme-2"
        ? refusal(400, `Slug '${slug}' is already in use`)
        : undefined,
    );
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(sent.map(({ slug }) => slug)).toEqual(["acme", "acme-2", "acme-3"]);
  });

  it("never names the address, not even when every one is taken", async () => {
    mockCreating(({ slug }) =>
      refusal(400, `Slug '${slug}' is already in use`),
    );
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(
      await within(dialog).findByText(
        "We couldn't create it. Check your connection and try again.",
      ),
    ).toBeDefined();
    expect(sent).toHaveLength(6);
    expect(normalizeWhitespace(dialog)).not.toMatch(/slug|acme-/i);
  });

  it("makes an address for a name with no Latin letter, on plain HTTP too", async () => {
    // No browser has `crypto.randomUUID` there.
    vi.stubGlobal("crypto", {
      getRandomValues: webcrypto.getRandomValues.bind(webcrypto),
    });
    onTestFinished(() => void vi.unstubAllGlobals());
    mockCreating();
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "株式会社");
    await press(dialog, "Create 株式会社");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0].slug).toMatch(/^team-[0-9a-f]{8}$/);
  });

  it("asks for a name, and for one that isn't too long", async () => {
    mockCreating();
    const dialog = await openDialog("Your team plan is ready");
    await press(dialog, "Create organization");
    expect(await within(dialog).findByText("Enter a name.")).toBeDefined();

    await userEvent.click(nameField(dialog));
    await userEvent.paste("a".repeat(101));
    expect(
      await within(dialog).findByText("Use 100 characters or fewer."),
    ).toBeDefined();
    expect(sent).toEqual([]);
  });

  it("keeps the form when creating fails", async () => {
    mockCreating(() => refusal(500, "Internal error"));
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(
      await within(dialog).findByText(
        "We couldn't create it. Check your connection and try again.",
      ),
    ).toBeDefined();
    expect(nameField(dialog).value).toBe("Acme");
    expect(
      within(dialog)
        .getByRole("button", { name: "Create Acme" })
        .hasAttribute("disabled"),
    ).toBe(false);
  });

  // The right to create one can come with the plan, and goes with it: then the
  // server answers 403.
  it.each([409, 403])(
    "asks AutoGPT for a plan when its own was withdrawn (%i), with the company filled in",
    async (status) => {
      mockCreating(() => {
        context = NOTHING;
        return refusal(status, "Refused.");
      });
      const dialog = await openDialog("Your team plan is ready");
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      const ask = await screen.findByRole("dialog", {
        name: "No team plan is set up for you yet",
      });
      expect(
        within(ask).getByLabelText<HTMLInputElement>("Company name").value,
      ).toBe("Acme");
      expect(
        within(ask).getByText(
          "Your team plan was withdrawn while this page was open, so nothing was created. If you didn't expect that, reply to the person you bought it from.",
        ),
      ).toBeDefined();
      // Without the first, it would be created with no plan.
      expect(sent).toMatchObject([
        { for_team_plan: true, team_plan_version: "as-shown" },
      ]);
      expect(router.replace).not.toHaveBeenCalled();
    },
  );

  it.each([
    ["its answer was lost", "org-acme", "Acme", null],
    [
      "another tab made it, whose plan covers them",
      "org-new",
      "Acme 2",
      "org-new",
    ],
  ])(
    "opens the organization that is there after all: %s",
    async (_, id, name, covering_org_id) => {
      mockCreating(() => {
        organizations = [
          NOTHING,
          { ...NOTHING, id, name, slug: "acme", is_personal: false },
        ];
        context = { ...NOTHING, covering_org_id };
        return refusal(409, "Not ready.");
      });
      openHome(START_ORGANIZATION_HREF);
      render(<Toaster />);
      const dialog = await screen.findByRole("dialog");
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      expect(
        await screen.findByText(
          "Your organization was already created, so we opened it.",
        ),
      ).toBeDefined();
      expect(useOrgTeamStore.getState().activeOrgID).toBe(id);
      expect(router.replace).toHaveBeenCalledWith("/home");
      expect(screen.queryByText(/was withdrawn/)).toBeNull();
    },
  );

  it.each([
    ["has loaded", true],
    ["hasn't loaded yet when the form opens", false],
  ])(
    "doesn't take an organization they were in before for the one that was to be created, when the list %s",
    async (_, hasLoaded) => {
      organizations = [NOTHING, ACME];
      if (hasLoaded) {
        useOrgTeamStore.getState().setOrgs(organizations.map(normalizeOrg));
      }
      mockCreating(() => {
        context = { ...NOTHING, covering_org_id: ACME.id };
        return refusal(409, "Not ready.");
      });
      const dialog = await openDialog("Your team plan is ready");
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      expect(await screen.findByText(/was withdrawn/)).toBeDefined();
      expect(router.replace).not.toHaveBeenCalled();
    },
  );

  it("says so when it can't check whether the organization was created, and checks again", async () => {
    let isAway = false;
    server.use(
      http.get("/api/proxy/api/orgs", () =>
        isAway ? refusal(500, "Down") : undefined,
      ),
    );
    mockCreating(() => {
      context = NOTHING;
      organizations = [NOTHING, ACME];
      isAway = sent.length === 1;
      return refusal(409, "Not ready.");
    });
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(await within(dialog).findByText(UNCHECKED)).toBeDefined();
    expect(screen.queryByText(/was withdrawn/)).toBeNull();
    expect(within(dialog).getByText("15, one is yours")).toBeDefined();
    expect(nameField(dialog).value).toBe("Acme");
    await press(dialog, "Create Acme");

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id),
    );
    expect(sent).toHaveLength(2);
  });

  it("claims nothing of an organization with that name when it couldn't read the ones there were", async () => {
    let isAway = true;
    server.use(
      http.get("/api/proxy/api/orgs", () =>
        isAway ? refusal(500, "Down") : undefined,
      ),
    );
    organizations = [NOTHING, ACME];
    mockCreating(() => {
      context = NOTHING;
      isAway = false;
      return refusal(409, "Not ready.");
    });
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(await within(dialog).findByText(UNCHECKED)).toBeDefined();
    expect(router.replace).not.toHaveBeenCalled();

    // Closed, it lets go of a plan that is no more.
    await press(dialog, "Not now");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await userEvent.click(
      await screen.findByRole("button", { name: "Start again" }),
    );
    expect(
      await screen.findByRole("dialog", {
        name: "No team plan is set up for you yet",
      }),
    ).toBeDefined();
  });

  it("shows what changed when another plan is read while it is open, also when that is the credits alone", async () => {
    mockCreating();
    const queryClient = new QueryClient();
    openHome(START_ORGANIZATION_HREF, queryClient);
    const dialog = await screen.findByRole("dialog");
    await userEvent.type(nameField(dialog), "Acme");
    expect(normalizeWhitespace(dialog)).not.toContain("Credits");

    context = {
      ...READY,
      team_plan_terms: { ...TERMS, credits: 100_000, version: "changed" },
    };
    void queryClient.invalidateQueries();
    expect(
      await within(dialog).findByText(PLAN_CHANGED_MEANWHILE),
    ).toBeDefined();
    expect(normalizeWhitespace(dialog)).toContain(
      "Credits$1,000.00, included · was $2,500.00",
    );
    expect(sent).toEqual([]);

    await press(dialog, "Create Acme");
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ team_plan_version: "changed" });
  });

  it("creates nothing on terms they weren't shown: shows the new ones, keeps what was typed, and starts on those", async () => {
    mockCreating((body) => {
      if (body.team_plan_version === "changed") return;
      context = {
        ...READY,
        team_plan_terms: { ...TERMS, seats: 20, version: "changed" },
      };
      return HttpResponse.json(
        { detail: "Changed.", code: "team_plan_changed" },
        { status: 409 },
      );
    });
    const dialog = await openDialog("Your team plan is ready");
    expect(within(dialog).getByText("15, one is yours")).toBeDefined();
    await userEvent.type(nameField(dialog), "Acme");
    await userEvent.type(
      within(dialog).getByLabelText("About Acme (optional)"),
      "We bake bread.",
    );
    await press(dialog, "Create Acme");

    expect(await within(dialog).findByText(PLAN_CHANGED)).toBeDefined();
    expect(normalizeWhitespace(dialog)).toContain(
      "20, one is yours · was 15Last dayJun 30, 2027Owner",
    );
    expect(within(dialog).queryByText(/We couldn't create it/)).toBeNull();
    expect(router.push).not.toHaveBeenCalled();
    expect(router.replace).not.toHaveBeenCalled();

    await press(dialog, "Create Acme");
    await waitFor(() => expect(sent).toHaveLength(2));
    const typed = { name: "Acme", description: "We bake bread." };
    expect(sent).toMatchObject([
      { ...typed, for_team_plan: true, team_plan_version: "as-shown" },
      { ...typed, for_team_plan: true, team_plan_version: "changed" },
    ]);
  });

  it.each([
    [
      "changed",
      TERMS,
      { tier: "ENTERPRISE", ends_at: LATER, credits: 100_000 },
      "PlanEnterprise plan · was Team planSeats15, one is yoursLast dayDec 31, 2027 · was Jun 30, 2027Credits$1,000.00, included · was $2,500.00Owner",
    ],
    [
      "taken away",
      TERMS,
      { ends_at: null, credits: 0 },
      "PlanTeam planSeats15, one is yoursLast dayno end date · was Jun 30, 2027Creditsnone · was $2,500.00Owner",
    ],
    [
      "added",
      { ...TERMS, ends_at: null, credits: 0 },
      { ends_at: LATER, credits: 100_000 },
      "PlanTeam planSeats15, one is yoursLast dayDec 31, 2027 · was no end dateCredits$1,000.00, included · was noneOwner",
    ],
    [
      "never there",
      { ...TERMS, ends_at: null, credits: 0 },
      { seats: 20 },
      "PlanTeam planSeats20, one is yours · was 15Owner",
    ],
  ] as const)(
    "has a row for each term that was %s, with what it was",
    async (_, before, change, rows) => {
      context = { ...READY, team_plan_terms: before };
      mockCreating(() => {
        context = {
          ...READY,
          team_plan_terms: { ...before, ...change, version: "changed" },
        };
        return refusal(409, "Changed.");
      });
      const dialog = await openDialog("Your team plan is ready");
      expect(normalizeWhitespace(dialog)).not.toMatch(/Credits|no end date/);
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      await within(dialog).findByText(PLAN_CHANGED);
      expect(normalizeWhitespace(dialog)).toContain(rows);
    },
  );

  it("takes the name the plan has by now, and keeps the text about the company", async () => {
    mockCreating(({ name }) => {
      if (name === "Acme Holding") return;
      context = { ...READY, team_plan_organization_name: "Acme Holding" };
      return refusal(409, "Your team plan can't start any more");
    });
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await userEvent.type(
      within(dialog).getByLabelText("About Acme (optional)"),
      "We bake bread.",
    );
    await press(dialog, "Create Acme");

    expect(await within(dialog).findByText(PLAN_CHANGED)).toBeDefined();
    await press(dialog, "Create Acme Holding");
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toMatchObject({
      name: "Acme Holding",
      description: "We bake bread.",
    });
  });

  it("says why the account may not create one, and no more that the plan kept it from that", async () => {
    mockCreating(() => {
      context = { ...READY, team_plan_terms: { ...TERMS, seats: 20 } };
      return refusal(403, "Not enabled.");
    });
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(
      await within(dialog).findByText("We couldn't create it. Not enabled."),
    ).toBeDefined();
    expect(within(dialog).queryByText(PLAN_CHANGED)).toBeNull();
  });

  it.each([
    [409, "Your team plan changed while this page was open."],
    [403, "Creating organizations is not enabled for this account."],
  ])(
    "gives the server's reason when it refuses with %i though the same plan still waits",
    async (status, reason) => {
      mockCreating(() => refusal(status, reason));
      const dialog = await openDialog("Your team plan is ready");
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      expect(
        await within(dialog).findByText(`We couldn't create it. ${reason}`),
      ).toBeDefined();
      expect(nameField(dialog).value).toBe("Acme");
    },
  );

  it("doesn't say the plan is gone when that can't be read", async () => {
    mockCreating(() => {
      server.use(
        http.get("/api/proxy/api/orgs/default", () => refusal(400, "Away")),
      );
      return refusal(409, "Not now.");
    });
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    expect(
      await within(dialog).findByText("We couldn't create it. Not now."),
    ).toBeDefined();
  });

  it("shows a waiting invitation first", async () => {
    invitations = [NORTHWIND];
    const dialog = await openDialog("One invitation is waiting for you");

    expect(within(dialog).getByText("Northwind invited you")).toBeDefined();
    expect(within(dialog).getByText("Or start your own")).toBeDefined();
    await press(dialog, "View the invitation to Northwind");
    expect(router.push).toHaveBeenCalledWith("/home?invitation=inv-northwind");
  });

  it("waits to know of a waiting invitation, however late the answer", async () => {
    context = { ...READY, team_plan_organization_name: "Acme" };
    const answer = holdInvitations();
    const queryClient = new QueryClient();
    openHome(START_ORGANIZATION_HREF, queryClient);
    await allButInvitations(queryClient);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByRole("button", { name: "Create Acme" })).toBeNull();

    answer([NORTHWIND]);
    expect(
      await screen.findByRole("dialog", {
        name: "One invitation is waiting for you",
      }),
    ).toBeDefined();
  });

  it("lets them create it when the invitations can't be read", async () => {
    server.use(
      http.get("/api/proxy/api/invitations/pending", () =>
        refusal(500, "Down"),
      ),
    );
    mockCreating();
    openHome(START_ORGANIZATION_HREF, retriesAtOnce());
    const dialog = await screen.findByRole("dialog", {
      name: "Your team plan is ready",
    });
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");
    await waitFor(() => expect(sent).toHaveLength(1));
  });

  it("can't be swiped away on a phone while it creates", async () => {
    vi.stubGlobal("innerWidth", 390);
    // A drawer that follows a finger captures its pointer first.
    const follow = vi.fn();
    Object.defineProperty(Element.prototype, "setPointerCapture", {
      configurable: true,
      value: follow,
    });
    onTestFinished(() => {
      vi.unstubAllGlobals();
      Reflect.deleteProperty(Element.prototype, "setPointerCapture");
    });
    mockCreating(() => refusal(500, "Down"));
    const finish = holdCreating();
    const dialog = await openDialog("Your team plan is ready");
    fireEvent.pointerDown(within(dialog).getByText("Seats"));
    expect(follow).toHaveBeenCalled();
    fireEvent.pointerUp(within(dialog).getByText("Seats"));

    fireEvent.change(nameField(dialog), { target: { value: "Acme" } });
    const create = within(dialog).getByRole("button", { name: "Create Acme" });
    fireEvent.click(create);
    await waitFor(() => expect(create).toHaveProperty("disabled", true));
    follow.mockClear();
    fireEvent.pointerDown(within(dialog).getByText("Seats"));
    expect(follow).not.toHaveBeenCalled();

    finish();
    await within(dialog).findByText(/^We couldn't create it\./);
  });

  it("stays with the organization that is being created", async () => {
    invitations = [NORTHWIND];
    mockCreating(() => refusal(500, "Down"));
    const finish = holdCreating();
    const dialog = await openDialog("One invitation is waiting for you");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    const view = within(dialog).getByRole("button", {
      name: "View the invitation to Northwind",
    });
    await waitFor(() => expect(view.hasAttribute("disabled")).toBe(true));
    fireEvent.click(view);
    await userEvent.keyboard("{Escape}");

    finish();
    await within(dialog).findByText(/^We couldn't create it\./);
    expect(nameField(dialog).value).toBe("Acme");
    expect(router.push).not.toHaveBeenCalled();
  });

  it.each([
    [
      "another plan",
      { ...READY, team_plan_organization_name: "Globex" },
      /^Your team plan for Globex is ready/,
    ],
    ["no plan", NOTHING, "Turn on notifications"],
  ])(
    "keeps the form while it creates, though %s was read meanwhile",
    async (_, later, homeSays) => {
      mockCreating();
      const finish = holdCreating();
      const queryClient = new QueryClient();
      openHome(START_ORGANIZATION_HREF, queryClient);
      const dialog = await screen.findByRole("dialog", {
        name: "Your team plan is ready",
      });
      await userEvent.type(nameField(dialog), "Acme");
      await press(dialog, "Create Acme");

      context = later;
      void queryClient.refetchQueries();
      await screen.findByText(homeSays);
      expect(
        screen.getByRole("dialog", { name: "Your team plan is ready" }),
      ).toBe(dialog);
      expect(nameField(dialog).value).toBe("Acme");
      const submit = within(dialog).getByRole("button", {
        name: "Create Acme",
      });
      expect(submit.hasAttribute("disabled")).toBe(true);
      fireEvent.click(submit);

      finish();
      await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
      expect(sent).toHaveLength(1);
    },
  );

  it("ties each field to what is wrong with it", async () => {
    const dialog = await openDialog("Your team plan is ready");
    expect(nameField(dialog).required).toBe(true);
    const about = within(dialog).getByLabelText(/^About the company/);
    fireEvent.change(about, { target: { value: "a".repeat(2_001) } });
    await press(dialog, "Create organization");

    await waitFor(() =>
      expect(about.getAttribute("aria-invalid")).toBe("true"),
    );
    expect(about).toBe(
      within(dialog).getByRole("textbox", {
        name: /^About the company/,
        description: /^Must be 2,000 characters or less/,
      }),
    );
    expect(
      within(dialog).getByRole("textbox", {
        name: "Organization name",
        description: "Enter a name.",
      }),
    ).toBeDefined();
  });

  it("creates it on Enter, also with an invitation above the form", async () => {
    invitations = [NORTHWIND];
    mockCreating();
    const dialog = await openDialog("One invitation is waiting for you");
    await userEvent.type(nameField(dialog), "Acme{Enter}");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ name: "Acme", for_team_plan: true });
    expect(router.push).not.toHaveBeenCalled();
  });

  it("keeps to the plan when the payment setting can't be read", async () => {
    payment.current = {
      isPaymentEnabled: false,
      isResolved: true,
      isPending: false,
      isError: true,
    };
    mockCreating();
    openHome(START_ORGANIZATION_HREF, retriesAtOnce());
    const dialog = await screen.findByRole("dialog", {
      name: "Your team plan is ready",
    });
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ for_team_plan: true });
  });

  it("closes on Not now with nothing created", async () => {
    mockCreating();
    const dialog = await openDialog("Your team plan is ready");
    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Not now");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toEqual([]);
  });
});

describe("without a plan", () => {
  it("creates nothing, and writes the email that asks for one", async () => {
    context = NOTHING;
    const user = userEvent.setup();
    const dialog = await openDialog("No team plan is set up for you yet");
    expect(
      within(dialog).queryByRole("button", { name: /^Create/ }),
    ).toBeNull();
    expect(within(dialog).queryByText(/was withdrawn/)).toBeNull();

    await user.type(within(dialog).getByLabelText("Company name"), "Acme");
    const people =
      within(dialog).getByLabelText<HTMLInputElement>("How many people?");
    expect(people.value).toBe("5");
    await user.clear(people);
    await user.type(people, "15");

    const message =
      "Hello, I'd like a team plan on AutoGPT. Company: Acme. People: 15. My account: nora@acme.com.";
    const mail = new URL(
      within(dialog)
        .getByRole("link", { name: "Email AutoGPT" })
        .getAttribute("href") ?? "",
    );
    expect(mail.pathname).toBe("sales@agpt.co");
    expect(mail.searchParams.get("subject")).toBe("Team plan for Acme");
    expect(mail.searchParams.get("body")).toBe(message);

    await user.click(
      within(dialog).getByRole("button", { name: "Copy the message" }),
    );
    expect(
      await within(dialog).findByText("Copied. Send it to sales@agpt.co."),
    ).toBeDefined();
    expect(await navigator.clipboard.readText()).toBe(message);
  });

  it.each(["", "0", "-3", "2.5"])(
    "says nothing of people for '%s'",
    async (count) => {
      context = NOTHING;
      const dialog = await openDialog("No team plan is set up for you yet");
      fireEvent.change(within(dialog).getByLabelText("How many people?"), {
        target: { value: count },
      });

      const href = within(dialog)
        .getByRole("link", { name: "Email AutoGPT" })
        .getAttribute("href");
      expect(new URL(href ?? "").searchParams.get("body")).toBe(
        "Hello, I'd like a team plan on AutoGPT. My account: nora@acme.com.",
      );
    },
  );

  it.each([
    ["the server says it couldn't read it", () => (context = UNREAD)],
    [
      "the question fails",
      () =>
        server.use(
          http.get("/api/proxy/api/orgs/default", () => refusal(500, "Down")),
        ),
    ],
  ])("never says there is none when %s, and tries again", async (_, fail) => {
    fail();
    openHome(START_ORGANIZATION_HREF);
    const dialog = await screen.findByRole("dialog", {
      name: "We couldn't check your team plan",
    });
    expect(
      within(dialog).queryByText(/An organization starts with/),
    ).toBeNull();

    let answer = () => {};
    const later = new Promise<DefaultOrgResponse>((resolve) => {
      answer = () => resolve(READY);
    });
    onTestFinished(() => answer());
    server.use(getGetV2GetPersonalOrganizationContextMockHandler(() => later));
    await press(dialog, "Try again");
    // Nor while it asks.
    await waitFor(() =>
      expect(
        within(dialog)
          .getByRole("button", { name: "Try again" })
          .hasAttribute("disabled"),
      ).toBe(true),
    );

    answer();
    expect(
      await screen.findByRole("dialog", { name: "Your team plan is ready" }),
    ).toBeDefined();
  });

  it("keeps the plan it knows when a later look can't be read", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { staleTime: Infinity } },
    });
    const home = openHome("/home", queryClient);
    await screen.findByText(/^Your team plan is ready/);
    context = UNREAD;
    await userEvent.click(
      screen.getByRole("button", { name: "Create organization" }),
    );
    const dialog = await screen.findByRole("dialog", {
      name: "Your team plan is ready",
    });
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(nameField(dialog)).toBeDefined();
    home.unmount();
  });

  it("asks the server once more before it says there is none", async () => {
    // Home's own reading, which the dialog finds again.
    const queryClient = new QueryClient({
      defaultOptions: { queries: { staleTime: Infinity } },
    });
    context = { ...NOTHING, team_plan_ready: null };
    const home = openHome("/home", queryClient);
    await screen.findByText("Turn on notifications");
    home.unmount();

    context = READY;
    openHome(START_ORGANIZATION_HREF, queryClient);
    await screen.findByRole("dialog");
    expect(
      screen.getByRole("dialog", { name: "Your team plan is ready" }),
    ).toBeDefined();
  });

  it("doesn't take Home's earlier answer for a question that failed", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { staleTime: Infinity } },
    });
    context = NOTHING;
    const home = openHome("/home", queryClient);
    await screen.findByText("Turn on notifications");
    home.unmount();

    server.use(
      http.get("/api/proxy/api/orgs/default", () => refusal(500, "Down")),
    );
    openHome(START_ORGANIZATION_HREF, queryClient);
    await screen.findByRole("dialog");
    expect(
      screen.getByRole("dialog", { name: "We couldn't check your team plan" }),
    ).toBeDefined();
  });
});

it("opens nothing while organizations are off", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
  const queryClient = new QueryClient();
  openHome(START_ORGANIZATION_HREF, queryClient);

  expect(await screen.findByText("Turn on notifications")).toBeDefined();
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByRole("dialog")).toBeNull();
});

describe("on a server without payments", () => {
  it("has no bar for a plan the dialog wouldn't mention", async () => {
    isPaymentEnabled = false;
    openHome();

    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    expect(screen.queryByText(/^Your team plan is ready/)).toBeNull();
  });

  it("creates an organization with no word of plans", async () => {
    isPaymentEnabled = false;
    context = NOTHING;
    mockCreating();
    const dialog = await openDialog("Create organization");
    expect(normalizeWhitespace(dialog)).not.toMatch(/plan|seat/i);

    await userEvent.type(nameField(dialog), "Acme");
    await press(dialog, "Create Acme");
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ for_team_plan: false, description: null });
    expect(sent[0]).not.toHaveProperty("team_plan_version");
  });

  it("shows a waiting invitation first, however late the answer", async () => {
    isPaymentEnabled = false;
    context = NOTHING;
    const answer = holdInvitations();
    const queryClient = new QueryClient();
    openHome(START_ORGANIZATION_HREF, queryClient);
    await allButInvitations(queryClient);
    expect(screen.queryByRole("dialog")).toBeNull();

    answer([NORTHWIND]);
    const dialog = await screen.findByRole("dialog", {
      name: "One invitation is waiting for you",
    });
    expect(normalizeWhitespace(dialog)).not.toMatch(/plan|seat/i);
    await press(dialog, "View the invitation to Northwind");
    expect(router.push).toHaveBeenCalledWith("/home?invitation=inv-northwind");
  });
});
