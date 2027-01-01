import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { getGetV2ListSessionsQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import { getGetV2GetOrganizationPlanQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2GetOrganizationPlanStatusMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { PlanReturnNotice } from "@/services/org-team/PlanReturnNotice";
import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  TODAY,
  workInAcme as openAcme,
} from "@/tests/integrations/org-plan-status";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { delay, http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { CopilotTenantScopeProvider } from "../../../CopilotTenantScopeContext";
import { usePlanCardStore } from "../components/HomePlan/planCardStore";
import { EmptySession } from "../EmptySession";

// What Home says of the organization's plan: Acme's last day is Fri, Jan 15,
// 2027, its owner is Dana, and today is Jan 5 unless a test says.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

const USAGE_NOTICE = "The usage notice";
const READ_ONLY = "read-only until renewed";

let chats: ReturnType<typeof chat>[];

beforeEach(() => {
  window.localStorage.clear();
  chats = [];
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
    // In the server's order: the newest first, and pinned chats before them
    // unless told otherwise.
    http.get("*/api/chat/sessions", ({ request }) => {
      if (request.headers.get("X-Org-Id") !== ACME.id) {
        return HttpResponse.json({}, { status: 400 });
      }
      const { searchParams } = new URL(request.url);
      const sessions = chats.toSorted((a, b) =>
        b.updated_at.localeCompare(a.updated_at),
      );
      if (searchParams.get("pinned_first") !== "false") {
        sessions.sort((a, b) => Number(b.pinned) - Number(a.pinned));
      }
      return HttpResponse.json({ sessions, total: chats.length });
    }),
  );
});

afterEach(() => {
  process.env.TZ = "UTC";
  vi.useRealTimers();
});

function openHome({
  needsTeamPlan = false,
  queryClient,
  chatOrganizationId,
}: {
  needsTeamPlan?: boolean;
  queryClient?: QueryClient;
  /** Where the chat runs, when that isn't said to be the open organization. */
  chatOrganizationId?: string;
} = {}) {
  const home = (
    <EmptySession
      createTeamId={null}
      onCreateTeamChange={() => {}}
      isTeamContextReady
      canSelectCreateTeam={false}
      isCreatingSession={false}
      onCreateSession={() => {}}
      onSend={vi.fn()}
      isSendPaused={needsTeamPlan}
      needsTeamPlan={needsTeamPlan}
      usageNotice={needsTeamPlan ? USAGE_NOTICE : undefined}
    />
  );
  return render(
    <>
      {chatOrganizationId ? (
        <CopilotTenantScopeProvider
          organizationId={chatOrganizationId}
          teamId={null}
        >
          {home}
        </CopilotTenantScopeProvider>
      ) : (
        home
      )}
      <PlanStateProbe />
      <PlanReturnNotice />
      <Toaster />
    </>,
    { queryClient },
  );
}

function openHomeAndWatch() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return { queryClient, ...openHome({ queryClient }) };
}

async function planStateIs(state: string) {
  await waitFor(() =>
    expect(screen.getByTestId("plan-state").textContent).toBe(state),
  );
}

function messageBox() {
  return screen.getByLabelText("Chat message input") as HTMLTextAreaElement;
}

function chat(
  id: string,
  title: string | null,
  day: string,
  { pinned = false } = {},
) {
  return {
    id,
    title,
    pinned,
    created_at: "2026-12-01T12:00:00Z",
    updated_at: `${day}T12:00:00Z`,
    is_processing: false,
    organization_id: ACME.id,
    team_id: "team-sales",
  };
}

function person(id: string, name: string | null, isOwner = false) {
  return {
    id: `m-${id}`,
    user_id: id,
    email: `${id}@acme.test`,
    name,
    is_owner: isOwner,
    is_you: id === "sam",
    is_admin: false,
    is_billing_manager: false,
    joined_at: new Date("2026-01-01T00:00:00Z"),
  } satisfies OrgMemberResponse;
}

/** Acme with *status*, and with the plan that goes with it. */
function workInAcme(
  status: OrgPlanStatus | (() => OrgPlanStatus),
  options?: Parameters<typeof openAcme>[1],
) {
  openAcme(status, options);
  useAuthStore.setState({ user: { id: "sam" } as User });
  const { state, ...facts } = typeof status === "function" ? status() : status;
  answerPlan(state === "ending" ? "active" : state, facts);
  answerMembers("Dana");
}

function answerMembers(ownerName: string | null) {
  server.use(
    http.get(`*/api/orgs/${ACME.id}/members`, () =>
      HttpResponse.json([
        person("dana", ownerName, true),
        person("sam", "Sam"),
      ]),
    ),
  );
}

/** The members, or an error while *isUp* says no. */
function answerMembersWhen(isUp: () => boolean) {
  const asked = vi.fn();
  server.use(
    http.get(`*/api/orgs/${ACME.id}/members`, () => {
      asked();
      return isUp()
        ? HttpResponse.json([
            person("dana", "Dana", true),
            person("sam", "Sam"),
          ])
        : HttpResponse.json({ detail: "down" }, { status: 503 });
    }),
  );
  return { asked };
}

/** Time enough for a few more rounds of asking, if there were any. */
async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
}

/** The answer to `GET /api/orgs/{id}/plan`. */
function answerPlan(
  state: OrgPlanResponse["state"],
  facts: Partial<OrgPlanStatus> = {},
) {
  server.use(
    http.get(`*/api/orgs/${ACME.id}/plan`, () =>
      HttpResponse.json({
        org_id: ACME.id,
        state,
        owner_name: facts.owner_name ?? "Dana",
        can_renew: facts.can_renew ?? true,
        ends_at: facts.ends_at ?? null,
        full_access_until: facts.full_access_until ?? null,
      }),
    ),
  );
}

describe("a plan that ends within two weeks", () => {
  it.each([
    [
      "2027-01-05T12:00:00Z",
      "Acme's plan ends on Fri, Jan 15, in 10 days. After that it's read-only until renewed. Nothing is deleted.",
      true,
    ],
    [
      "2027-01-12T12:00:00Z",
      "Acme's plan ends on Fri, Jan 15, in 3 days. After that it's read-only until renewed. Nothing is deleted.",
      false,
    ],
    [
      "2027-01-14T12:00:00Z",
      "Acme's plan ends tomorrow, Fri, Jan 15. After that it's read-only until renewed. Nothing is deleted.",
      false,
    ],
    [
      "2027-01-15T12:00:00Z",
      "Acme's plan ends today. From tomorrow it's read-only until renewed. Nothing is deleted.",
      false,
    ],
  ])(
    "tells those who can renew it, on %s",
    async (now, message, canBeHidden) => {
      workInAcme(planStatus({ state: "ending", can_renew: true }));
      vi.setSystemTime(new Date(now));
      openHome();

      expect(await screen.findByText(message)).toBeDefined();
      expect(
        await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
      ).toBeDefined();
      expect(
        screen.queryByRole("button", { name: "Hide until tomorrow" }) !== null,
      ).toBe(canBeHidden);
      expect(messageBox().disabled).toBe(false);
    },
  );

  it.each([
    [
      "those who can renew it",
      true,
      "2027-01-05T12:00:00Z",
      "Acme's plan ends on Fri, Jan 15, in 10 days. Everything works until Mon, Jan 18. After that it's read-only until renewed. Nothing is deleted.",
    ],
    [
      "those who can renew it, on the last day",
      true,
      "2027-01-15T12:00:00Z",
      "Acme's plan ends today. Everything works until Mon, Jan 18. After that it's read-only until renewed. Nothing is deleted.",
    ],
    [
      "a member, on the last day",
      false,
      "2027-01-15T12:00:00Z",
      "Acme's plan ends today. Everything works until Mon, Jan 18. After that it's read-only until renewed. Nothing you make will be deleted. Dana, its owner, looks after the plan.",
    ],
    [
      "a member",
      false,
      "2027-01-05T12:00:00Z",
      "Acme's plan ends on Fri, Jan 15. Everything works until Mon, Jan 18. After that it's read-only until renewed. Nothing you make will be deleted. Dana, its owner, looks after the plan.",
    ],
  ])(
    "names the day everything stops, with grace days, to %s",
    async (_, can_renew, now, message) => {
      workInAcme(
        planStatus({
          state: "ending",
          can_renew,
          full_access_until: new Date("2027-01-19T00:00:00Z"),
        }),
      );
      vi.setSystemTime(new Date(now));
      openHome();

      expect(await screen.findByText(message)).toBeDefined();
    },
  );

  it("stays hidden for the day, and is back the next", async () => {
    workInAcme(planStatus({ state: "ending", can_renew: true }));
    const { unmount } = openHome();
    fireEvent.click(
      await screen.findByRole("button", { name: "Hide until tomorrow" }),
    );
    expect(screen.queryByText(new RegExp(READ_ONLY))).toBeNull();
    unmount();

    const again = openHome();
    await planStateIs("ending");
    expect(screen.queryByText(new RegExp(READ_ONLY))).toBeNull();
    again.unmount();

    vi.setSystemTime(new Date("2027-01-06T12:00:00Z"));
    openHome();
    expect(await screen.findByText(/in 9 days/)).toBeDefined();
  });

  it("stays hidden until the person's own next day", async () => {
    process.env.TZ = "America/New_York";
    workInAcme(planStatus({ state: "ending", can_renew: true }));
    vi.setSystemTime(new Date("2027-01-05T23:00:00Z"));
    const { unmount } = openHome();
    expect(await screen.findByText(/in 10 days/)).toBeDefined();
    fireEvent.click(
      screen.getByRole("button", { name: "Hide until tomorrow" }),
    );
    unmount();

    vi.setSystemTime(new Date("2027-01-06T01:00:00Z"));
    const sameEvening = openHome();
    await planStateIs("ending");
    expect(screen.queryByText(new RegExp(READ_ONLY))).toBeNull();
    sameEvening.unmount();

    vi.setSystemTime(new Date("2027-01-06T13:00:00Z"));
    openHome();
    expect(await screen.findByText(/in 9 days/)).toBeDefined();
  });

  it("tells a member once, and again three days before the end", async () => {
    const message =
      "Acme's plan ends on Fri, Jan 15. After that it's read-only until renewed. Nothing you make will be deleted. Dana, its owner, looks after the plan.";
    workInAcme(planStatus({ state: "ending" }));
    const { unmount } = openHome();
    expect(await screen.findByText(message)).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Email AutoGPT to renew" }),
    ).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Got it" }));
    expect(screen.queryByText(message)).toBeNull();
    unmount();

    vi.setSystemTime(new Date("2027-01-08T12:00:00Z"));
    const later = openHome();
    await planStateIs("ending");
    expect(screen.queryByText(message)).toBeNull();
    later.unmount();

    vi.setSystemTime(new Date("2027-01-12T12:00:00Z"));
    openHome();
    expect(await screen.findByText(message)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Got it" })).toBeNull();
  });

  it.each([
    [
      "the day before",
      "2027-01-14T12:00:00Z",
      "Acme's plan ends tomorrow, Fri, Jan 15. After that it's read-only until renewed. Nothing you make will be deleted. Dana, its owner, looks after the plan.",
    ],
    [
      "on the last day",
      "2027-01-15T12:00:00Z",
      "Acme's plan ends today. From tomorrow it's read-only until renewed. Nothing you make will be deleted. Dana, its owner, looks after the plan.",
    ],
  ])("tells a member %s in a short form", async (_, now, message) => {
    workInAcme(planStatus({ state: "ending" }));
    vi.setSystemTime(new Date(now));
    openHome();

    expect(await screen.findByText(message)).toBeDefined();
  });

  it("tells again of a new last day", async () => {
    workInAcme(planStatus({ state: "ending" }));
    const { unmount } = openHome();
    fireEvent.click(await screen.findByRole("button", { name: "Got it" }));
    unmount();

    workInAcme(
      planStatus({
        state: "ending",
        ends_at: new Date("2027-01-17T00:00:00Z"),
      }),
    );
    openHome();
    expect(await screen.findByText(/ends on Sat, Jan 16/)).toBeDefined();
  });
});

describe("a plan that has ended", () => {
  it("says so at the end date on a Home left open, without a reload", async () => {
    const endsSoon = new Date(TODAY.getTime() + 60_000);
    const facts = {
      ends_at: endsSoon,
      full_access_until: endsSoon,
      can_renew: true,
    };
    const asked = vi.fn(() =>
      planStatus({
        ...facts,
        state: new Date() < endsSoon ? "ending" : "ended",
      }),
    );
    workInAcme(planStatus({ ...facts, state: "ending" }), { fakeTimers: true });
    server.use(getGetV2GetOrganizationPlanStatusMockHandler(asked));
    openHome();
    await planStateIs("ending");
    expect(messageBox().disabled).toBe(false);
    expect(asked).toHaveBeenCalledTimes(1);

    await act(() => vi.advanceTimersByTimeAsync(62_000));

    expect(
      await screen.findByRole("region", { name: /^Acme's plan ended/ }),
    ).toBeDefined();
    expect(messageBox().disabled).toBe(true);
    expect(asked).toHaveBeenCalledTimes(2);
  });

  it("tells those who can renew it how, and turns the message box off", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: true }));
    openHome();

    const card = await screen.findByRole("region", {
      name: "Acme's plan ended on Jan 15",
    });
    expect(
      within(card).getByText(
        "Acme is read-only for now. Everyone's chats, workflows and results are saved. AutoGPT renews plans by email, and Acme switches back on by itself.",
      ),
    ).toBeDefined();
    fireEvent.click(
      await within(card).findByRole("button", {
        name: "Email AutoGPT to renew",
      }),
    );
    expect(await screen.findByRole("dialog")).toBeDefined();
    expect(messageBox().disabled).toBe(true);
    expect(messageBox().placeholder).toBe(
      "New chats start again when the plan is renewed",
    );
    expect(screen.queryByText(/Only you see this chat/)).toBeNull();
  });

  it("doesn't say that it has no card before it knows whether the plan ended", async () => {
    const said: (boolean | null)[] = [];
    onTestFinished(
      usePlanCardStore.subscribe(({ isShown }) => said.push(isShown)),
    );
    workInAcme(planStatus({ state: "ended" }));
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan-status`, async () => {
        await delay(200);
        return HttpResponse.json(planStatus({ state: "ended" }));
      }),
    );
    openHome();

    await screen.findByRole("region", { name: "Acme's plan ended on Jan 15" });
    await waitFor(() => expect(said.at(-1)).toBe(true));
    expect(said).not.toContain(false);
  });

  it.each([
    { can_renew: true, name: "Email AutoGPT to renew" },
    { can_renew: false, name: "Ask Dana to renew" },
  ])("keeps the place of $name while it loads", async ({ can_renew, name }) => {
    workInAcme(planStatus({ state: "ended", can_renew }));
    let answer = () => {};
    const held = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    server.use(
      http.get(`*/api/orgs/${ACME.id}/:what`, async ({ params }) => {
        if (params.what !== "plan-status") await held;
      }),
    );
    openHome();

    const card = await screen.findByRole("region", { name: /plan ended/ });
    expect(within(card).getByTestId("plan-button-loading")).toBeDefined();
    expect(within(card).queryByRole("button", { name })).toBeNull();
    answer();
    expect(await within(card).findByRole("button", { name })).toBeDefined();
    expect(within(card).queryByTestId("plan-button-loading")).toBeNull();
  });

  it("asks once for members that can't be read, and keeps its button", async () => {
    workInAcme(planStatus({ state: "ended" }));
    const { asked } = answerMembersWhen(() => false);
    openHome();
    const card = await screen.findByRole("region", { name: /plan ended/ });
    const button = await within(card).findByRole("button", {
      name: "Ask Dana to renew",
    });

    await settle();

    expect(asked).toHaveBeenCalledTimes(1);
    expect(button.isConnected).toBe(true);
    expect(within(card).queryByTestId("plan-button-loading")).toBeNull();
  });

  it("stops asking for a plan that can't be read", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: true }));
    const asked = vi.fn();
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan`, () => {
        asked();
        return HttpResponse.json({ detail: "down" }, { status: 503 });
      }),
    );
    openHome();
    const card = await screen.findByRole("region", { name: /plan ended/ });
    await waitFor(() =>
      expect(within(card).queryByTestId("plan-button-loading")).toBeNull(),
    );

    await settle();
    const { length } = asked.mock.calls;
    await settle();

    expect(asked).toHaveBeenCalledTimes(length);
    expect(within(card).queryByTestId("plan-button-loading")).toBeNull();
  });

  it("opens the message once the members can be read again", async () => {
    let isUp = false;
    workInAcme(planStatus({ state: "ended" }));
    answerMembersWhen(() => isUp);
    openHome();
    const button = await screen.findByRole("button", {
      name: "Ask Dana to renew",
    });

    isUp = true;
    fireEvent.click(button);

    expect(
      await screen.findByRole("dialog", { name: "Ask Dana to renew" }),
    ).toBeDefined();
    expect(button.isConnected).toBe(true);
  });

  it("tells a member whom to ask", async () => {
    workInAcme(planStatus({ state: "ended", owner_name: "Dana Scully" }));
    openHome();

    const card = await screen.findByRole("region", {
      name: "Acme's plan ended on Jan 15",
    });
    expect(
      within(card).getByText(
        "Acme is read-only for now. Your chats, workflows and results are saved. Dana, its owner, can renew the plan.",
      ),
    ).toBeDefined();
    fireEvent.click(
      await within(card).findByRole("button", { name: "Ask Dana to renew" }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Ask Dana to renew" }),
    ).toBeDefined();
    expect(
      within(card).queryByRole("button", { name: "Check again" }),
    ).toBeNull();
  });

  it("says after Check again that it isn't renewed, and then that it is", async () => {
    let status: OrgPlanStatus = planStatus({ state: "ended", can_renew: true });
    workInAcme(() => status);
    openHome();
    fireEvent.click(await screen.findByRole("button", { name: "Check again" }));
    expect(
      await screen.findByText("Checked just now. Not renewed yet."),
    ).toBeDefined();

    status = planStatus({ state: "none", can_renew: true, ends_at: null });
    answerPlan("active");
    fireEvent.click(screen.getByRole("button", { name: "Check again" }));

    expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
    expect(screen.getByText("Everything works again.")).toBeDefined();
    expect(screen.queryByText("Acme's plan ended on Jan 15")).toBeNull();
    expect(messageBox().disabled).toBe(false);
  });

  it.each([
    { open: "their own place", active: PERSONAL },
    { open: "Acme", active: ACME },
  ])(
    "tells once that the plan is back, with $open open",
    async ({ active }) => {
      let status: OrgPlanStatus = planStatus({
        state: "ended",
        can_renew: true,
      });
      workInAcme(() => status, { active });
      openHome({ chatOrganizationId: ACME.id });
      const checkAgain = await screen.findByRole("button", {
        name: "Check again",
      });

      status = planStatus({ state: "none", can_renew: true, ends_at: null });
      answerPlan("active");
      fireEvent.click(checkAgain);

      expect(
        await screen.findAllByText("Acme's plan was renewed"),
      ).toHaveLength(1);
    },
  );

  it("says that the plan is back once it can be read again", async () => {
    let status: OrgPlanStatus = planStatus({ state: "ended", can_renew: true });
    workInAcme(() => status);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    openHome({ queryClient });
    const checkAgain = await screen.findByRole("button", {
      name: "Check again",
    });

    status = planStatus({ state: "none", can_renew: true, ends_at: null });
    answerPlan("active");
    server.use(
      http.get(
        `*/api/orgs/${ACME.id}/plan`,
        () => HttpResponse.json({}, { status: 500 }),
        { once: true },
      ),
    );
    fireEvent.click(checkAgain);
    expect(await screen.findByText("Couldn't check the plan")).toBeDefined();
    expect(screen.queryByText("Acme's plan was renewed")).toBeNull();

    await queryClient.invalidateQueries({
      queryKey: getGetV2GetOrganizationPlanQueryKey(ACME.id),
    });
    expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
  });

  it("says when it couldn't check", async () => {
    workInAcme(planStatus({ state: "ended", can_renew: true }));
    openHome();
    const check = await screen.findByRole("button", { name: "Check again" });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan-status`, () =>
        HttpResponse.json({}, { status: 500 }),
      ),
    );
    fireEvent.click(check);

    expect(await screen.findByText("Couldn't check the plan")).toBeDefined();
    expect(screen.queryByText(/Checked just now/)).toBeNull();
    expect(screen.getByText("Acme's plan ended on Jan 15")).toBeDefined();
  });

  it("lists up to three recent chats to read", async () => {
    chats = [
      chat("c4", "Too old to list", "2027-01-01", { pinned: true }),
      chat("c3", "Notes from Tuesday", "2027-01-02"),
      chat("c1", "Follow-ups for this week", "2027-01-04"),
      chat("c2", null, "2027-01-03"),
    ];
    workInAcme(planStatus({ state: "ended" }));
    openHome();

    const list = await screen.findByRole("region", {
      name: "Your recent chats",
    });
    expect(within(list).getByText("Open to read")).toBeDefined();
    const links = within(list).getAllByRole("link");
    expect(links.map((link) => link.textContent)).toEqual([
      "Follow-ups for this week1d ago",
      "Untitled chat2d ago",
      "Notes from Tuesday3d ago",
    ]);
    expect(links[0].getAttribute("href")).toBe(
      "/home?sessionId=c1&organizationId=org-acme&teamId=team-sales",
    );
  });

  it("lists nothing for somebody who has no chats", async () => {
    workInAcme(planStatus({ state: "ended" }));
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    openHome({ queryClient });
    await screen.findByText("Acme's plan ended on Jan 15");
    await waitFor(() =>
      expect(
        queryClient
          .getQueriesData({ queryKey: getGetV2ListSessionsQueryKey() })
          .map(([, response]) => response),
      ).toEqual([
        expect.objectContaining({ data: { sessions: [], total: 0 } }),
      ]),
    );

    expect(screen.queryByText("Your recent chats")).toBeNull();
  });
});

describe("an organization without a plan", () => {
  it("tells those who can ask for one, and says when it has one", async () => {
    workInAcme(planStatus({ state: "none", can_renew: true, ends_at: null }));
    answerPlan("none");
    openHome({ needsTeamPlan: true });

    const card = await screen.findByRole("region", {
      name: "Acme has no plan yet",
    });
    expect(
      within(card).getByText(
        "Chats and workflows start when it has one. AutoGPT sets plans up by email, and Acme switches on by itself.",
      ),
    ).toBeDefined();
    expect(
      await within(card).findByRole("button", {
        name: "Email AutoGPT to set one up",
      }),
    ).toBeDefined();
    expect(messageBox().placeholder).toBe(
      "Chats start here when Acme has a plan",
    );
    expect(messageBox().disabled).toBe(true);
    expect(screen.queryByText(USAGE_NOTICE)).toBeNull();

    fireEvent.click(within(card).getByRole("button", { name: "Check again" }));
    expect(
      await screen.findByText("Checked just now. No plan yet."),
    ).toBeDefined();

    answerPlan("active");
    fireEvent.click(screen.getByRole("button", { name: "Check again" }));
    expect(await screen.findByText("Acme has a plan")).toBeDefined();
    expect(screen.getByText("Chats and workflows are on.")).toBeDefined();
  });

  const none = planStatus({ state: "none", ends_at: null, owner_name: null });

  it("tells a member whom to ask", async () => {
    workInAcme(none);
    openHome({ needsTeamPlan: true });

    const card = await screen.findByRole("region", {
      name: "Acme has no plan yet",
    });
    expect(
      within(card).getByText(
        "Chats and workflows start when Acme has a plan. Your chats, workflows and results are saved. Dana, its owner, can ask AutoGPT for one.",
      ),
    ).toBeDefined();
    fireEvent.click(
      await within(card).findByRole("button", { name: "Ask Dana" }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Ask Dana about Acme's plan" }),
    ).toBeDefined();
    expect(within(card).queryByText("Check again")).toBeNull();
    expect(messageBox().disabled).toBe(true);
    expect(messageBox().placeholder).toBe(
      "Chats start here when Acme has a plan",
    );
    expect(screen.queryByText(USAGE_NOTICE)).toBeNull();
  });

  it.each([
    [
      planStatus({ state: "ended", owner_name: "dana@acme.test" }),
      /are saved\. Its owner can renew the plan\.$/,
    ],
    [
      planStatus({ state: "grace", owner_name: "dana@acme.test" }),
      /Its owner can renew it\.$/,
    ],
  ])(
    "asks the owner to renew, not an address, when the owner has no name",
    async (status, sentence) => {
      workInAcme(status);
      answerMembers(null);
      openHome({ needsTeamPlan: status.state === "ended" });

      expect(await screen.findByText(sentence)).toBeDefined();
      expect(
        await screen.findByRole("button", { name: "Ask the owner to renew" }),
      ).toBeDefined();
      expect(screen.queryByText(/dana@acme\.test/)).toBeNull();
    },
  );

  it("asks the owner, not an address, when the owner has no name", async () => {
    workInAcme(none);
    answerPlan("none", { can_renew: false, owner_name: "dana@acme.test" });
    answerMembers(null);
    openHome({ needsTeamPlan: true });

    expect(
      await screen.findByText(
        /are saved\. Its owner can ask AutoGPT for one\.$/,
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Ask the owner" }),
    ).toBeDefined();
  });

  it("tells those who can renew a canceled plan how to start a new one", async () => {
    workInAcme({ ...none, can_renew: true });
    answerPlan("canceled");
    openHome({ needsTeamPlan: true });

    const card = await screen.findByRole("region", {
      name: "Acme's plan was canceled",
    });
    expect(
      within(card).getByText(
        "Chats and workflows start again with a new plan. Everyone's chats, workflows and results are saved. AutoGPT sets plans up by email.",
      ),
    ).toBeDefined();
    expect(
      await within(card).findByRole("button", {
        name: "Email AutoGPT to start a new one",
      }),
    ).toBeDefined();
    fireEvent.click(within(card).getByRole("button", { name: "Check again" }));
    expect(
      await screen.findByText("Checked just now. No new plan yet."),
    ).toBeDefined();

    answerPlan("active");
    fireEvent.click(await screen.findByRole("button", { name: "Check again" }));
    expect(await screen.findByText("Acme has a plan")).toBeDefined();
  });

  it("tells a member of a canceled plan", async () => {
    workInAcme(none);
    answerPlan("canceled", { can_renew: false });
    openHome({ needsTeamPlan: true });

    const card = await screen.findByRole("region", {
      name: "Acme's plan was canceled",
    });
    expect(
      within(card).getByText(
        "Chats and workflows start again when Acme has a plan. Your chats, workflows and results are saved. Dana, its owner, can ask AutoGPT for one.",
      ),
    ).toBeDefined();
    expect(
      await within(card).findByRole("button", { name: "Ask Dana" }),
    ).toBeDefined();
  });

  it.each(["none", "canceled"] as const)(
    "leaves a chat on the person's own AI connection alone, with the plan %s",
    async (state) => {
      workInAcme(none);
      answerPlan(state, { can_renew: false });
      const { queryClient } = openHomeAndWatch();
      await waitFor(() =>
        expect(
          queryClient.getQueryData(
            getGetV2GetOrganizationPlanQueryKey(ACME.id),
          ),
        ).toBeDefined(),
      );

      expect(screen.queryByText(/no plan yet|was canceled/)).toBeNull();
      expect(messageBox().disabled).toBe(false);
    },
  );
});

describe("the grace days of a plan that has ended", () => {
  const grace = planStatus({
    state: "grace",
    full_access_until: new Date("2027-01-26T00:00:00Z"),
  });

  it("tells those who can renew it until when everything works", async () => {
    workInAcme({ ...grace, can_renew: true });
    vi.setSystemTime(new Date("2027-01-18T12:00:00Z"));
    const { unmount } = openHome();

    expect(
      await screen.findByText(
        "Acme's plan ended on Jan 15. Everything works until Mon, Jan 25. After that it's read-only until renewed.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
    ).toBeDefined();
    expect(messageBox().disabled).toBe(false);
    fireEvent.click(
      screen.getByRole("button", { name: "Hide until tomorrow" }),
    );
    expect(screen.queryByText(/Everything works until/)).toBeNull();
    unmount();

    vi.setSystemTime(new Date("2027-01-22T12:00:00Z"));
    openHome();
    expect(await screen.findByText(/Everything works until/)).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Hide until tomorrow" }),
    ).toBeNull();
  });

  it("names a day after the turn of the year by its weekday alone", async () => {
    workInAcme({
      ...grace,
      ends_at: new Date("2026-12-21T00:00:00Z"),
      full_access_until: new Date("2027-01-08T00:00:00Z"),
    });
    vi.setSystemTime(new Date("2026-12-28T15:00:00Z"));
    openHome();

    expect(
      await screen.findByText(
        "Acme's plan ended on Dec 20. Everything works until Thu, Jan 7. Dana, its owner, can renew it.",
      ),
    ).toBeDefined();
  });

  it("tells a member whom to ask, and stays", async () => {
    workInAcme(grace);
    vi.setSystemTime(new Date("2027-01-18T12:00:00Z"));
    openHome();

    expect(
      await screen.findByText(
        "Acme's plan ended on Jan 15. Everything works until Mon, Jan 25. Dana, its owner, can renew it.",
      ),
    ).toBeDefined();
    fireEvent.click(
      await screen.findByRole("button", { name: "Ask Dana to renew" }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Ask Dana to renew" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /Hide|Got it/ })).toBeNull();
    expect(messageBox().disabled).toBe(false);
  });
});

it.each([
  { where: "in the person's own organization", active: PERSONAL, pays: true },
  { where: "with payments off", active: ACME, pays: false },
])("asks and says nothing $where", async ({ active, pays }) => {
  const asked = vi.fn(() => planStatus({ state: "ended", can_renew: true }));
  workInAcme(planStatus({ state: "ended", can_renew: true }), { active });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: pays }),
    getGetV2GetOrganizationPlanStatusMockHandler(asked),
  );
  openHome();
  await planStateIs("none");

  expect(asked).not.toHaveBeenCalled();
  expect(screen.queryByText(/plan ended/)).toBeNull();
  expect(messageBox().disabled).toBe(false);
});
