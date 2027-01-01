import { QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it } from "vitest";

import {
  servePlan,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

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

async function open(...plan: Parameters<typeof servePlan>) {
  const queryClient = new QueryClient();
  const asked = servePlan(...plan);
  render(
    <ChatUsageOrganizationContext.Provider value="org-acme">
      <ScheduledChatNoticeCard notice={PAUSED} />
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
