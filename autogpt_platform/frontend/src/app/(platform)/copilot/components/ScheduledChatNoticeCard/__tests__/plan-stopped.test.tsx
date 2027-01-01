import { QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import {
  servePlan,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";

import { ChatUsageOrganizationContext } from "../../../ChatUsageOrganizationContext";
import type { ScheduledChatNotice } from "../helpers";
import { ScheduledChatNoticeCard } from "../ScheduledChatNoticeCard";

const PAUSED: ScheduledChatNotice = {
  reason: "connection",
  headline: "Paused: “Briefing” can't use Twitter",
  body: "Its last 3 runs failed.",
  scheduleKey: "routine-1",
  actions: [
    { kind: "reconnect", label: "Reconnect Twitter", provider: "twitter" },
    { kind: "resume", label: "Resume" },
    { kind: "run_less_often", label: "Run less often" },
  ],
};

const SKIPPED: ScheduledChatNotice = {
  reason: "no_plan",
  headline: "Skipped: scheduled chats need a plan",
  body: "“Briefing” didn't run. Scheduled chats need a plan.",
  scheduleKey: "routine-1",
  actions: [
    { kind: "link", label: "Choose a plan", href: "/settings/billing" },
  ],
};

async function open(...plan: Parameters<typeof servePlan>) {
  await openNotice(PAUSED, ...plan);
}

async function openNotice(
  notice: ScheduledChatNotice,
  ...plan: Parameters<typeof servePlan>
) {
  const queryClient = new QueryClient();
  const asked = servePlan(...plan);
  server.use(getGetV2ListOrganizationMembersMockHandler([]));
  render(
    <ChatUsageOrganizationContext.Provider value="org-acme">
      <ScheduledChatNoticeCard notice={notice} />
    </ChatUsageOrganizationContext.Provider>,
    { queryClient },
  );
  await untilPlanDrawn(asked, queryClient);
}

beforeEach(openCompany);
afterEach(leaveCompany);

it("leaves the saying to the chat's box where that is off", async () => {
  await open("ended");
  expect(whatIsOff()).toEqual([
    "Reconnect Twitter",
    "Resume",
    "Run less often",
  ]);
  expect(screen.queryByText(/^This waits until/)).toBeNull();
});

it("says what it waits for where the chat still takes messages", async () => {
  await open("none", { hasOwnConnection: true });
  expect(screen.getByText("This waits until Acme has a plan.")).toBeDefined();
  expect(whatIsOff()).toHaveLength(3);
});

it("switches nothing off while the plan runs", async () => {
  await open("active");
  expect(screen.getByRole("button", { name: "Resume" })).toBeDefined();
  expect(whatIsOff()).toEqual([]);
});

it("sends a company's member to its owner for a plan", async () => {
  await openNotice(SKIPPED, "none");
  expect(screen.getByRole("button", { name: "Ask Nicholas" })).toBeDefined();
  expect(screen.queryByText("Choose a plan")).toBeNull();
});

it("lets the company's owner write to AutoGPT for one", async () => {
  const queryClient = new QueryClient();
  servePlan("canceled");
  const asked = vi.fn();
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    getGetV2GetOrganizationPlanMockHandler(() => {
      asked();
      return {
        org_id: "org-acme",
        state: "canceled" as const,
        tier: "BUSINESS",
        ends_at: new Date("2026-12-21T00:00:00Z"),
        full_access_until: null,
        seats: null,
        seats_in_use: null,
        owner_name: "Nicholas",
        can_renew: true,
      };
    }),
  );
  render(
    <ChatUsageOrganizationContext.Provider value="org-acme">
      <ScheduledChatNoticeCard notice={SKIPPED} />
    </ChatUsageOrganizationContext.Provider>,
    { queryClient },
  );
  await untilPlanDrawn(asked, queryClient);
  expect(
    screen.getByRole("button", { name: "Email AutoGPT to start a new one" }),
  ).toBeDefined();
  expect(screen.queryByText("Choose a plan")).toBeNull();
});

it("asks for nothing once the company's plan runs again", async () => {
  await openNotice(SKIPPED, "active");
  expect(screen.queryAllByRole("button")).toEqual([]);
  expect(screen.queryByRole("link")).toBeNull();
});

it("leads to the plans in one's own place", () => {
  const [acme] = useOrgTeamStore.getState().orgs;
  useOrgTeamStore.setState({
    orgs: [acme, { ...acme, id: "org-me", name: "Sam", isPersonal: true }],
    personalOrgID: "org-me",
  });
  render(
    <ChatUsageOrganizationContext.Provider value={null}>
      <ScheduledChatNoticeCard notice={SKIPPED} />
    </ChatUsageOrganizationContext.Provider>,
  );
  expect(
    screen.getByRole("link", { name: "Choose a plan" }).getAttribute("href"),
  ).toBe("/settings/billing");
});
