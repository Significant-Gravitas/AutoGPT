import { afterEach, beforeEach, expect, it } from "vitest";

import type { CopilotTurnJobInfo } from "@/app/api/__generated__/models/copilotTurnJobInfo";
import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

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

it.each([
  ["on the person's own AI connection, which goes on", "0 9 * * *", true],
  ["that runs once, which isn't kept for a plan", null, false],
] as const)(
  "without a plan a chat %s keeps its next run",
  async (_, cron, hasOwnConnection) => {
    const asked = servePlan("canceled", { hasOwnConnection });
    render(<FollowupListItem followup={followup(cron)} />);

    await waitFor(() => expect(asked).toHaveBeenCalled());
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(screen.getByText("Next in about 1 hour")).toBeDefined();
  },
);
