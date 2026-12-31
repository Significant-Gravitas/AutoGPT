import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { getGetV2ListSessionsQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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
}: { needsTeamPlan?: boolean; queryClient?: QueryClient } = {}) {
  return render(
    <>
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
      <PlanStateProbe />
      <Toaster />
    </>,
    { queryClient },
  );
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

/** Staff's answer to `GET /api/orgs/{id}/plan`. */
function answerPlan(state: string) {
  server.use(
    http.get(`*/api/orgs/${ACME.id}/plan`, () =>
      HttpResponse.json({
        org_id: ACME.id,
        state,
        owner_name: "Dana",
        can_renew: true,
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
        screen
          .getByRole("link", { name: "Email AutoGPT to renew" })
          .getAttribute("href"),
      ).toBe("/settings/billing?email=time");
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
      screen.queryByRole("link", { name: "Email AutoGPT to renew" }),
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
    expect(
      within(card)
        .getByRole("link", { name: "Email AutoGPT to renew" })
        .getAttribute("href"),
    ).toBe("/settings/billing?email=time");
    expect(messageBox().disabled).toBe(true);
    expect(messageBox().placeholder).toBe(
      "New chats start again when the plan is renewed",
    );
    expect(screen.queryByText(/Only you see this chat/)).toBeNull();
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
    expect(
      within(card)
        .getByRole("link", { name: "Ask Dana to renew" })
        .getAttribute("href"),
    ).toBe("/settings/billing");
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

  it("says that the plan is back though the first read of it fails", async () => {
    let status: OrgPlanStatus = planStatus({ state: "ended", can_renew: true });
    workInAcme(() => status);
    openHome({
      queryClient: new QueryClient({
        defaultOptions: { queries: { retry: false, retryDelay: 0 } },
      }),
    });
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
      within(card)
        .getByRole("link", { name: "Email AutoGPT to set one up" })
        .getAttribute("href"),
    ).toBe("/settings/billing?email=time");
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

  it.each([
    { who: "a member", canRenew: false, plan: "none" },
    {
      who: "the owner of one whose plan was canceled",
      canRenew: true,
      plan: "canceled",
    },
  ])("keeps the usage notice for $who", async ({ canRenew, plan }) => {
    workInAcme(
      planStatus({ state: "none", can_renew: canRenew, ends_at: null }),
    );
    answerPlan(plan);
    openHome({ needsTeamPlan: true });

    expect(await screen.findByText(USAGE_NOTICE)).toBeDefined();
    expect(screen.queryByText("Acme has no plan yet")).toBeNull();
    expect(messageBox().disabled).toBe(false);
  });
});

it("says nothing in the person's own organization", async () => {
  workInAcme(planStatus({ state: "ended", can_renew: true }), {
    active: PERSONAL,
  });
  openHome();
  await planStateIs("none");

  expect(screen.queryByText(/plan ended/)).toBeNull();
  expect(messageBox().disabled).toBe(false);
});
