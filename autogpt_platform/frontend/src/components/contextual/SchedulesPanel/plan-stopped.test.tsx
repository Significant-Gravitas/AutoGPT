import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getListPausedScheduledChatsMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  servePlan,
  STOPPED,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

import { SchedulesPanel } from "./SchedulesPanel";

beforeEach(() => {
  openCompany();
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    getListPausedScheduledChatsMockHandler([
      {
        schedule_key: "routine-1",
        title: "Briefing",
        session_id: "s1",
        reason: "error",
        provider: null,
        summary: "Paused after 3 failed runs",
        paused_at: new Date("2026-12-20T00:00:00Z"),
      },
    ]),
    http.get("*/api/schedules", () => HttpResponse.json([])),
    http.get("*/api/schedules/followups", () => HttpResponse.json([])),
  );
});

afterEach(leaveCompany);

async function open(
  state: Parameters<typeof servePlan>[0],
  { withHeading = true } = {},
) {
  const queryClient = new QueryClient();
  const asked = servePlan(state);
  render(
    <SchedulesPanel onGuidedPrompt={vi.fn()} withHeading={withHeading} />,
    { queryClient },
  );
  await screen.findByText("Briefing");
  await untilPlanDrawn(asked, queryClient);
}

it.each(STOPPED)(
  "starts nothing again, and still deletes (%s)",
  async (state) => {
    await open(state);
    expect(screen.getByText(/^Acme('s plan| has no plan)/)).toBeDefined();
    expect(whatIsOff()).toEqual(["New scheduled task", "Resume Briefing"]);
  },
);

it("says so in the dialog of a chat too", async () => {
  await open("ended", { withHeading: false });
  expect(whatIsOff()).toEqual(["New scheduled task", "Resume Briefing"]);
  expect(screen.getAllByText(/^Acme's plan ended/)).toHaveLength(1);
});

it("switches nothing off while the plan runs", async () => {
  await open("active");
  expect(whatIsOff()).toEqual([]);
  expect(screen.queryByText(/^Acme/)).toBeNull();
});
