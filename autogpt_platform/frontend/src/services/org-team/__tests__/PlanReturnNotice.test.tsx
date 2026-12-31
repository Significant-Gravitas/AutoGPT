import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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

// Any page: only the frame's part of it is here. The clock is on Jan 5, 2027.

type State = OrgPlanResponse["state"];

const MINUTE = 60_000;

let plan: { state: State; ends_at: string | null };
let asked: string[];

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

async function openPage(state: State, ends_at: string | null = null) {
  plan = { state, ends_at };
  render(
    <>
      <PlanReturnNotice />
      <Toaster />
    </>,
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
      expect(asked).toHaveLength(2);
      expect(screen.queryByText(title)).toBeNull();

      plan = { state: "active", ends_at: null };
      await pass(5 * MINUTE);
      expect(await screen.findByText(title)).toBeDefined();
      expect(screen.getByText(description)).toBeDefined();
      expect(asked).toHaveLength(3);

      await pass(60 * MINUTE);
      expect(asked).toHaveLength(3);
      expect(screen.queryAllByText(title).length).toBeLessThan(2);
    },
  );

  it("is told of though it stopped while the page was open", async () => {
    await openPage("active", "2027-01-05T14:00:00Z");
    plan = { state: "ended", ends_at: "2027-01-05T14:00:00Z" };
    await pass(120 * MINUTE + 2_000);
    expect(asked).toHaveLength(2);

    plan = { state: "active", ends_at: null };
    await pass(5 * MINUTE);
    expect(await screen.findByText("Acme's plan was renewed")).toBeDefined();
  });
});

describe("what it asks for", () => {
  it("is nothing more while a plan runs without an end", async () => {
    await openPage("active");
    await pass(24 * 60 * MINUTE);

    expect(asked).toHaveLength(1);
    expect(screen.queryByText(/plan was renewed|has a plan/)).toBeNull();
  });

  it("is the plan once a day while its last day is far away", async () => {
    await openPage("active", "2027-07-01T00:00:00Z");
    await pass(23 * 60 * MINUTE);
    expect(asked).toHaveLength(1);
    await pass(2 * 60 * MINUTE);
    expect(asked).toHaveLength(2);
  });

  it("is nothing at all with no company open", async () => {
    plan = { state: "ended", ends_at: null };
    useOrgTeamStore.setState({ activeOrgID: PERSONAL.id });
    render(<PlanReturnNotice />);
    await pass(10 * MINUTE);

    expect(asked).toEqual([]);
  });
});
