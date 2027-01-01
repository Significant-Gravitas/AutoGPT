import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import type { ReactElement } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { planOf } from "@/tests/integrations/org-plan";

import {
  asReadBy,
  LAST_DAY_DEC_20,
  NICHOLAS,
  PEOPLE,
  planForMember,
  SAM,
  TODAY,
} from "../../../settings/billing/__tests__/org-billing-fixtures";
import type { PlanLinePlace } from "../plan-line-words";
import { PlanLine } from "../PlanLine";
import { useChatWork } from "../useChatWork";
import { OWN, PLATFORM, serveChatConnections } from "./serve-plan";

const { initialize } = useAuthStore.getState();
const ENDED = {
  state: "ended",
  ends_at: LAST_DAY_DEC_20,
  full_access_until: LAST_DAY_DEC_20,
} satisfies Partial<OrgPlanResponse>;
const NONE = { state: "none", tier: null, ends_at: null } as const;
const CANCELED = { state: "canceled", ends_at: null } as const;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  useAuthStore.setState({ user: null, isUserLoading: false, initialize });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
  useCopilotUIStore.setState({ copilotLlmAuth: null });
});

const NOTHING_BOUGHT =
  "Nothing is bought here. A person at AutoGPT replies by email and sets it up.";

function emailNote() {
  return screen.getByText(/^Nothing is bought here\./).textContent;
}

function Chats() {
  const { offReason } = useChatWork(ACME.id);
  return <p>{offReason ?? "On"}</p>;
}

function PlanKnown({ organizationID }: { organizationID: string }) {
  const { isLoading } = useOrgPlan(organizationID);
  return <p>{isLoading ? "Waiting" : "Known"}</p>;
}

interface OpenArgs {
  viewer?: OrgMemberResponse;
  plan: OrgPlanResponse;
  people?: OrgMemberResponse[];
  place?: PlanLinePlace;
  // The organization open in the app, while the page's own is Acme.
  active?: typeof ACME;
  // The reader's chats run on their own AI connection.
  hasOwnConnection?: boolean;
}

// What a page would do with a control, once the plan is known or can't be.
function Off() {
  const { offReason } = useOrgWork(ACME.id);
  const { isLoading } = useOrgPlan(ACME.id);
  return <p>{isLoading ? "Asking" : (offReason ?? "On")}</p>;
}

function open({ place, ...args }: OpenArgs) {
  prepare(args);
  render(
    <>
      <PlanLine organizationID={ACME.id} place={place} />
      <Off />
    </>,
  );
}

function prepare({
  viewer = SAM,
  plan,
  people = PEOPLE,
  active = ACME,
  hasOwnConnection = false,
}: Omit<OpenArgs, "place">) {
  serveChatConnections(hasOwnConnection);
  useAuthStore.setState({
    user: { id: viewer.user_id, email: viewer.email } as User,
    isUserLoading: false,
    initialize: async () => {},
  });
  useOrgTeamStore.setState({
    activeOrgID: active.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  server.use(
    getGetV2GetOrganizationPlanMockHandler(plan),
    getGetV2ListOrganizationMembersMockHandler(asReadBy(viewer, people)),
    http.get("*/api/credits", () => HttpResponse.json({ credits: 217_440 })),
  );
}

const RETRY_MS = 60_000;

// As in the app, where a failed read is tried again after a while. Its timers are
// fake, so the wait for the next try ends with the test.
function renderWithRetries(line: ReactElement) {
  vi.useFakeTimers({ shouldAdvanceTime: true, now: TODAY });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: 3, retryDelay: RETRY_MS } },
  });
  onTestFinished(() => client.clear());
  render(<QueryClientProvider client={client}>{line}</QueryClientProvider>);
}

// The sentence and its link.
function lineWords() {
  const link = screen.queryByRole("button", { name: /^(Ask|Email) / });
  return link?.parentElement?.textContent ?? null;
}

describe("The line of a plan that has stopped", () => {
  it.each<[PlanLinePlace, boolean]>([
    ["page", true],
    ["files", true],
    ["skills", true],
    ["memory", true],
    ["submissions", true],
    ["chat", true],
    ["run", false],
    ["schedule", false],
    ["connect", false],
    ["get", false],
    ["switches", false],
  ])("on a %s is read aloud by itself: %s", async (place, isRead) => {
    open({ plan: planForMember(ENDED), place });
    await screen.findByRole("button", { name: "Ask Nicholas to renew" });
    expect(screen.queryByRole("status") !== null).toBe(isRead);
  });

  it("stays, with the owner the plan names, when the members can't be read", async () => {
    const refused = vi.fn();
    prepare({ plan: planForMember(ENDED) });
    server.use(
      http.get("*/api/orgs/:orgId/members", () => {
        refused();
        return HttpResponse.json({ detail: "down" }, { status: 503 });
      }),
    );
    renderWithRetries(<PlanLine organizationID={ACME.id} />);
    await screen.findByRole("button", { name: "Ask Nicholas to renew" });
    expect(refused).toHaveBeenCalledTimes(1);

    await act(() => vi.advanceTimersByTimeAsync(RETRY_MS));
    await waitFor(() => expect(refused).toHaveBeenCalledTimes(2));
    expect(lineWords()).toMatch(/^Acme's plan ended.*Ask Nicholas to renew$/);
  });

  it("shows its sentence together with the link", async () => {
    const arrival = Promise.withResolvers<void>();
    const asked = vi.fn();
    open({ plan: planForMember(ENDED) });
    server.use(
      http.get("*/api/orgs/:orgId/members", async () => {
        asked();
        await arrival.promise;
        return HttpResponse.json(PEOPLE);
      }),
    );
    try {
      await waitFor(() => expect(asked).toHaveBeenCalled());
      expect(screen.queryByText(/^Acme's plan ended/)).toBeNull();
    } finally {
      arrival.resolve();
    }
    expect(await screen.findByText(/^Acme's plan ended/)).toBeDefined();
    expect(lineWords()).toMatch(/Ask Nicholas to renew$/);
  });

  it.each<[PlanLinePlace, string]>([
    [
      "page",
      "Acme's plan ended on Dec 20. It's read-only for now, and everything is saved.",
    ],
    ["run", "Acme's plan ended on Dec 20. Runs start again when it's renewed."],
    [
      "schedule",
      "Paused because Acme's plan ended on Dec 20. It runs again by itself once the plan is renewed.",
    ],
    [
      "chat",
      "Acme's plan ended on Dec 20. This chat is open to read, and everything is saved.",
    ],
    [
      "connect",
      "Acme's plan ended on Dec 20, so nothing new can be connected until it's renewed. Removing still works.",
    ],
    [
      "get",
      "Acme's plan ended on Dec 20, so nothing new can be connected until it's renewed.",
    ],
    [
      "switches",
      "Acme's plan ended on Dec 20, so nothing new can be turned on until it's renewed. Turning one off still works.",
    ],
  ])("says on a %s that it has ended", async (place, sentence) => {
    open({ plan: planForMember(ENDED), place });
    await screen.findByRole("button", { name: "Ask Nicholas to renew" });
    expect(lineWords()).toBe(`${sentence} Ask Nicholas to renew`);
    expect(
      screen.getByText("Read-only until Acme's plan is renewed"),
    ).toBeDefined();
  });

  it.each<[PlanLinePlace, string]>([
    ["files", "Files can be added"],
    ["skills", "Skills can be added, changed and published"],
    ["memory", "Skills can be changed"],
    ["submissions", "Workflows can be submitted"],
  ])("says what is off on a page of %s", async (place, canBe) => {
    open({ plan: planForMember(NONE), place });
    await waitFor(() =>
      expect(lineWords()).toBe(
        `Acme has no plan yet. ${canBe} when it has one. Ask Nicholas`,
      ),
    );
    cleanup();
    open({ plan: planForMember(CANCELED), place });
    await waitFor(() =>
      expect(lineWords()).toBe(
        `Acme's plan was canceled. ${canBe} again with a new plan. Ask Nicholas`,
      ),
    );
  });

  it.each([
    [
      "none",
      NONE,
      "Acme has no plan yet, so nothing new can be connected until it has one. Removing still works.",
    ],
    [
      "canceled",
      CANCELED,
      "Acme's plan was canceled, so nothing new can be connected until it has a new one. Removing still works.",
    ],
  ])(
    "says by a Connect that the plan is %s, whatever the reader's chats run on",
    async (_, state, sentence) => {
      open({
        plan: planForMember(state),
        place: "connect",
        hasOwnConnection: true,
      });
      await waitFor(() => expect(lineWords()).toBe(`${sentence} Ask Nicholas`));
    },
  );

  it.each([
    [
      "missing",
      NONE,
      "Acme has no plan yet. Chats and workflows start when it has one.",
      "Email AutoGPT to set one up",
      "Starts when Acme has a plan",
    ],
    [
      "canceled",
      CANCELED,
      "Acme's plan was canceled. Chats and workflows start again with a new plan.",
      "Email AutoGPT to start a new one",
      "Starts again when Acme has a plan",
    ],
  ])(
    "says anywhere that it is %s, with what each reader can do",
    async (_, state, sentence, emailLabel, offReason) => {
      open({ plan: planForMember(state), place: "run" });
      await screen.findByRole("button", { name: "Ask Nicholas" });
      expect(lineWords()).toBe(`${sentence} Ask Nicholas`);
      expect(screen.getByText(offReason)).toBeDefined();
      cleanup();

      open({ viewer: NICHOLAS, plan: planOf(state), place: "run" });
      const email = await screen.findByRole("button", { name: emailLabel });
      await userEvent.setup().click(email);
      expect(
        await screen.findByRole("dialog", {
          name: "Email AutoGPT about Acme's plan",
        }),
      ).toBeDefined();
      expect(emailNote()).toBe(
        `${NOTHING_BOUGHT} Acme then switches on by itself.`,
      );
    },
  );

  it.each([
    ["missing", NONE, "Acme has no plan yet. Workflows start when it has one."],
    [
      "canceled",
      CANCELED,
      "Acme's plan was canceled. Workflows start again with a new plan.",
    ],
  ])(
    "leaves chats out while it is %s, for someone whose chats run on their own AI connection",
    async (_, state, sentence) => {
      open({ plan: planForMember(state), hasOwnConnection: true });
      await waitFor(() => expect(lineWords()).toBe(`${sentence} Ask Nicholas`));
    },
  );

  it.each(["active", "grace", "not_required"] as const)(
    "says nothing, and nothing is off, while the plan is %s",
    async (state) => {
      open({ plan: planForMember({ state }) });
      expect(await screen.findByText("On")).toBeDefined();
      expect(screen.queryByRole("status")).toBeNull();
    },
  );

  it("says nothing, and nothing is off, when the plan can't be read", async () => {
    prepare({ plan: planForMember(ENDED) });
    server.use(
      http.get("*/api/orgs/:orgId/plan", () => {
        return HttpResponse.json({ detail: "down" }, { status: 503 });
      }),
    );
    render(
      <>
        <PlanLine />
        <Off />
      </>,
    );
    expect(await screen.findByText("On")).toBeDefined();
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("opens the owner's written message from another organization's page", async () => {
    open({ plan: planForMember(ENDED), active: PERSONAL });
    await userEvent
      .setup()
      .click(
        await screen.findByRole("button", { name: "Ask Nicholas to renew" }),
      );
    expect(
      await screen.findByRole("dialog", { name: "Ask Nicholas to renew" }),
    ).toBeDefined();
  });

  it("opens the written renewal for someone who can renew it", async () => {
    open({ viewer: NICHOLAS, plan: planOf(ENDED) });
    await userEvent
      .setup()
      .click(
        await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
      );
    expect(
      await screen.findByRole("dialog", {
        name: "Email AutoGPT to renew Acme's plan",
      }),
    ).toBeDefined();
    expect(screen.getByRole("radio", { name: "More time" })).toHaveProperty(
      "checked",
      true,
    );
    expect(emailNote()).toBe(
      `${NOTHING_BOUGHT} Acme then switches back on by itself.`,
    );

    // This page shows no numbers, and more seats switch nothing on.
    await userEvent
      .setup()
      .click(screen.getByRole("radio", { name: "More seats" }));
    expect(emailNote()).toBe(NOTHING_BOUGHT);
  });

  it.each([
    ["the open organization", ACME, true],
    ["another organization than the open one", PERSONAL, false],
  ])(
    "for %s, sends the balance along only if it is that one's",
    async (_, active, isTold) => {
      const balanceAsked = vi.fn();
      open({ viewer: NICHOLAS, plan: planOf(ENDED), active });
      server.use(
        http.get("*/api/credits", () => {
          balanceAsked();
          return HttpResponse.json({ credits: 217_440 });
        }),
      );
      const user = userEvent.setup();
      await user.click(
        await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
      );
      const dialog = within(await screen.findByRole("dialog"));

      if (!isTold) {
        expect(
          dialog.queryByRole("radio", { name: "More credits" }),
        ).toBeNull();
        expect(balanceAsked).not.toHaveBeenCalled();
        return;
      }
      await user.click(
        await dialog.findByRole("radio", { name: "More credits" }),
      );
      expect(
        await dialog.findByText(/We have \$2,174\.40 in credits left/),
      ).toBeDefined();
    },
  );

  it("waits, without a plan, until it is known what the reader's chats run on", async () => {
    const arrival = Promise.withResolvers<void>();
    const asked = vi.fn();
    open({ plan: planForMember(NONE) });
    server.use(
      http.get("*/api/chat/connections", async () => {
        asked();
        await arrival.promise;
        return HttpResponse.json({ offers: [] });
      }),
    );
    try {
      await waitFor(() => expect(asked).toHaveBeenCalled());
      expect(screen.queryByRole("status")).toBeNull();
    } finally {
      arrival.resolve();
    }
    expect(
      await screen.findByText(/Chats and workflows start when it has one\./),
    ).toBeDefined();
  });

  it("goes by the AI connection the reader picked, not by the default one", async () => {
    open({ plan: planForMember(NONE) });
    server.use(
      getGetV2ListChatConnectionsMockHandler200({ offers: [PLATFORM, OWN] }),
    );
    await screen.findByText(/Chats and workflows start when it has one\./);

    act(() =>
      useCopilotUIStore.setState({
        copilotLlmAuth: {
          authProvider: "codex",
          credentialId: "cred-1",
        },
      }),
    );
    expect(
      await screen.findByText(/^Acme has no plan yet\. Workflows start/),
    ).toBeDefined();
  });

  it("keeps chats off once the plan has ended, whatever they run on", async () => {
    prepare({ plan: planForMember(ENDED), hasOwnConnection: true });
    render(<Chats />);
    expect(
      await screen.findByText("Read-only until Acme's plan is renewed"),
    ).toBeDefined();
  });

  it("asks for no plan of a personal organization", async () => {
    const asked = vi.fn();
    prepare({ plan: planForMember(ENDED), active: PERSONAL });
    server.use(
      http.get("*/api/orgs/:orgId/plan", () => {
        asked();
        return HttpResponse.json(planForMember(ENDED));
      }),
    );
    render(
      <>
        <PlanLine />
        <PlanKnown organizationID={PERSONAL.id} />
      </>,
    );
    expect(await screen.findByText("Known")).toBeDefined();
    expect(asked).not.toHaveBeenCalled();
  });

  it("waits for the list of organizations before it calls the plan known", async () => {
    prepare({ plan: planForMember({ state: "active" }) });
    useOrgTeamStore.setState({ orgs: [], isLoaded: false });
    render(<PlanKnown organizationID={ACME.id} />);
    expect(screen.getByText("Waiting")).toBeDefined();

    act(() => useOrgTeamStore.setState({ orgs: [ACME], isLoaded: true }));
    expect(await screen.findByText("Known")).toBeDefined();
  });

  it("speaks of workflows alone when it can't be read what the reader's chats run on", async () => {
    open({ plan: planForMember(NONE) });
    server.use(
      http.get("*/api/chat/connections", () =>
        HttpResponse.json({ detail: "down" }, { status: 503 }),
      ),
    );
    expect(
      await screen.findByText(
        /^Acme has no plan yet\. Workflows start when it has one\./,
      ),
    ).toBeDefined();
  });

  it("comes after one failed look at the reader's connections, not after every retry", async () => {
    const refused = vi.fn();
    prepare({ plan: planForMember(NONE) });
    server.use(
      http.get("*/api/chat/connections", () => {
        refused();
        return HttpResponse.json({ detail: "down" }, { status: 503 });
      }),
    );
    renderWithRetries(<PlanLine organizationID={ACME.id} place="run" />);
    expect(
      await screen.findByText(
        /^Acme has no plan yet\. Workflows start when it has one\./,
      ),
    ).toBeDefined();
    expect(refused).toHaveBeenCalledTimes(1);
  });

  it.each([
    "connect",
    "get",
    "switches",
    "chat",
    "files",
    "skills",
    "memory",
    "submissions",
  ] as const)(
    "by a %s doesn't ask what the reader's chats run on",
    async (place) => {
      const asked = vi.fn();
      open({ plan: planForMember(NONE), place });
      server.use(
        http.get("*/api/chat/connections", () => {
          asked();
          return HttpResponse.json({ offers: [] });
        }),
      );
      await screen.findByRole("button", { name: "Ask Nicholas" });
      expect(asked).not.toHaveBeenCalled();
    },
  );

  it("asks the owner without naming them where only an address is known", async () => {
    open({
      plan: planForMember({ ...ENDED, owner_name: NICHOLAS.email }),
      people: [{ ...NICHOLAS, name: "" }, SAM],
    });
    expect(
      await screen.findByRole("button", { name: "Ask the owner to renew" }),
    ).toBeDefined();
  });
});
