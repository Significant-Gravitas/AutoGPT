import { QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it } from "vitest";

import type { CopilotTurnJobInfo } from "@/app/api/__generated__/models/copilotTurnJobInfo";
import {
  servePlan,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

import { FollowupListItem } from "./FollowupListItem";

beforeEach(() => openCompany());
afterEach(leaveCompany);

function followup(cron: string | null): CopilotTurnJobInfo {
  return {
    id: "followup-1",
    name: "Briefing",
    user_id: "user-1",
    message: "Write the briefing",
    cron,
    next_run_time: new Date(Date.now() + 3_600_000).toISOString(),
    organization_id: "org-acme",
  };
}

const RENEWED = "Paused until the plan is renewed";
const HAS_ONE = "Paused until Acme has a plan";

it.each([
  ["ended", RENEWED, "0 9 * * *", false],
  ["ended", RENEWED, null, false],
  ["ended", RENEWED, "0 9 * * *", true],
  ["canceled", HAS_ONE, "0 9 * * *", false],
  ["none", HAS_ONE, "0 9 * * *", false],
] as const)(
  "a scheduled chat waits while the server holds it (%s)",
  async (state, paused, cron, hasOwnConnection) => {
    servePlan(state, { hasOwnConnection });
    render(<FollowupListItem followup={followup(cron)} />);

    expect(await screen.findByText(paused)).toBeDefined();
    expect(screen.queryByText(/^Next/)).toBeNull();
  },
);

it.each(["canceled", "none"] as const)(
  "a chat that runs once says on what its run hangs (%s)",
  async (state) => {
    servePlan(state);
    render(<FollowupListItem followup={followup(null)} />);

    const next = await screen.findByText(
      "Next in about 1 hour, if Acme has a plan by then",
    );
    expect(next.title).toMatch(/^Next run: .+, if Acme has a plan by then$/);
  },
);

it.each(["0 9 * * *", null])(
  "on the person's own AI connection a chat keeps its next run without a plan (%s)",
  async (cron) => {
    const asked = servePlan("canceled", { hasOwnConnection: true });
    const queryClient = new QueryClient();
    render(<FollowupListItem followup={followup(cron)} />, { queryClient });

    await untilPlanDrawn(asked, queryClient);
    expect(screen.getByText("Next in about 1 hour")).toBeDefined();
  },
);
