import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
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

import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  PERSONAL,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import { useOrgTeamStore } from "../store";
import { PlanReturnNotice } from "../PlanReturnNotice";
import { usePlanReturn } from "../usePlanReturn";

// Any page: only the frame's part of it is here. The clock is on Jan 5, 2027.

type State = OrgPlanResponse["state"];

const MINUTE = 60_000;

let plan: { state: State; ends_at: string | null };
let asked: string[];
let rendered: ReturnType<typeof render>;

beforeEach(() => {
  asked = [];
  plan = { state: "active", ends_at: null };
  workInAcme(planStatus({ state: "none" }), { fakeTimers: true });
  server.use(
    http.get("*/api/orgs/:id/plan", ({ params }) => {
      asked.push(String(params.id));
      return HttpResponse.json({
        org_id: params.id,
        owner_name: "Dana",
        can_renew: false,
        ...plan,
      });
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
});

async function openPage(
  state: State,
  ends_at: string | null = null,
  beside: ReactNode = null,
) {
  plan = { state, ends_at };
  rendered = render(
    <>
      <PlanReturnNotice />
      {beside}
      <Toaster />
    </>,
    // Its own, which a second render keeps.
    {
      queryClient: new QueryClient({
        defaultOptions: { queries: { retry: false } },
      }),
    },
  );
  await waitFor(() => expect(asked).toEqual([ACME.id]));
}

async function pass(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

describe("a plan that is back while a page is open", () => {
  it.each([
    ["ended", "Acme's plan was renewed", "Everything works again."],
    ["none", "Acme has a plan", "Chats and workflows are on."],
    ["canceled", "Acme has a plan", "Chats and workflows are on."],
  ] as const)(
    "is told of once, after it was %s",
    async (state, title, description) => {
      await openPage(state);
      await pass(5 * MINUTE);
      await waitFor(() => expect(asked).toHaveLength(2));
      expect(screen.queryByText(title)).toBeNull();

      plan = { state: "active", ends_at: null };
      await pass(5 * MINUTE);
      expect(await screen.findAllByText(title)).toHaveLength(1);
      expect(screen.getByText(description)).toBeDefined();
      await waitFor(() => expect(asked).toHaveLength(3));

      await pass(59 * MINUTE);
      expect(asked).toHaveLength(3);
    },
  );

  it("is told of though it stopped while the page was open", async () => {
    await openPage("active", "2027-01-05T14:00:00Z");
    plan = { state: "ended", ends_at: "2027-01-05T14:00:00Z" };
    await pass(120 * MINUTE + 2_000);
    await waitFor(() => expect(asked).toHaveLength(2));

    plan = { state: "active", ends_at: null };
    await pass(5 * MINUTE);
    expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
  });
});

it("tells of one return once, though Home watched that company too", async () => {
  function HomeInAcme() {
    usePlanReturn(ACME.id);
    return null;
  }
  await openPage("ended");
  const globex = { ...ACME, id: "org-globex", name: "Globex" };
  act(() =>
    useOrgTeamStore.setState({
      activeOrgID: globex.id,
      orgs: [PERSONAL, ACME, globex],
    }),
  );
  // Home asks as it opens, and tells of it.
  plan = { state: "active", ends_at: null };
  rendered.rerender(
    <>
      <PlanReturnNotice />
      <HomeInAcme />
      <Toaster />
    </>,
  );
  expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
  await pass(MINUTE);
  await waitFor(() =>
    expect(screen.queryByText("Acme's plan was renewed")).toBeNull(),
  );

  act(() => useOrgTeamStore.setState({ activeOrgID: ACME.id }));
  // Shorter than a message stays.
  await pass(1_000);
  expect(screen.queryByText("Acme's plan was renewed")).toBeNull();
});

it("tells of one return once with both watches on the same company", async () => {
  function HomeInAcme() {
    usePlanReturn(ACME.id);
    return null;
  }
  await openPage("ended", null, <HomeInAcme />);
  plan = { state: "active", ends_at: null };
  await pass(5 * MINUTE);
  expect(await screen.findAllByText("Acme's plan was renewed")).toHaveLength(1);
  // Shorter than a message stays.
  await pass(2_000);
  expect(screen.getAllByText("Acme's plan was renewed")).toHaveLength(1);
});

describe("what it asks for", () => {
  it("is the plan once a day while its last day is far away", async () => {
    await openPage("active", "2027-07-01T00:00:00Z");
    await pass(23 * 60 * MINUTE);
    expect(asked).toHaveLength(1);
    await pass(2 * 60 * MINUTE);
    await waitFor(() => expect(asked).toHaveLength(2));
    expect(screen.queryByText(/plan was renewed|has a plan/)).toBeNull();
  });

  it("is the plan every hour while it says no last day, as to a member", async () => {
    await openPage("active");
    await pass(59 * MINUTE);
    expect(asked).toHaveLength(1);
    plan = { state: "ended", ends_at: null };
    await pass(MINUTE);
    await waitFor(() => expect(asked).toHaveLength(2));

    plan = { state: "active", ends_at: null };
    await pass(5 * MINUTE);
    expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
  });

  it("is the plan every five minutes when it runs past its last day here", async () => {
    await openPage("active", "2027-01-05T11:59:00Z");
    await pass(5 * MINUTE + 1_000);
    await waitFor(() => expect(asked).toHaveLength(2));
  });

  it("is nothing at all with payments off", async () => {
    server.use(getGetPlatformConfigMockHandler({ payment_enabled: false }));
    const configs = vi.fn();
    function countConfigs({ request }: { request: Request }) {
      if (request.url.includes("platform-config")) configs();
    }
    server.events.on("response:mocked", countConfigs);
    onTestFinished(() => {
      server.events.removeListener("response:mocked", countConfigs);
    });
    render(<PlanReturnNotice />);
    await waitFor(() => expect(configs).toHaveBeenCalled());
    await pass(10 * MINUTE);

    expect(asked).toEqual([]);
  });

  it("is nothing at all with no company open", async () => {
    plan = { state: "ended", ends_at: null };
    useOrgTeamStore.setState({ activeOrgID: PERSONAL.id });
    render(<PlanReturnNotice />);
    await pass(10 * MINUTE);

    expect(asked).toEqual([]);
  });
});
