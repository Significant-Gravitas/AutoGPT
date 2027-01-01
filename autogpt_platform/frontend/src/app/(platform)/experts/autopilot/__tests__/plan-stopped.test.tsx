import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getListExpertsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2GetLibraryAgentResponseMock,
  getGetV2GetLibraryAgentsByIdsMockHandler200,
  getGetV2ListLibraryAgentsMockHandler200,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getListCopilotSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import {
  RUNNING,
  servePlan,
  STOPPED,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import AutopilotPage from "../page";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/experts/autopilot",
  useSearchParams: () => new URLSearchParams(),
}));

const WORKFLOW = getGetV2GetLibraryAgentResponseMock({
  id: "lib-1",
  graph_id: "graph-1",
  name: "Weekly follow-ups",
  organization_id: "org-acme",
  team_id: null,
});
const SCHEDULE: GraphExecutionJobInfo = {
  id: "schedule-1",
  name: "Every Monday",
  user_id: "user-1",
  graph_id: "graph-1",
  graph_version: 1,
  cron: "0 9 * * 1",
  timezone: "UTC",
  next_run_time: "2027-01-11T09:00:00Z",
  input_data: {},
  input_credentials: {},
  expert_id: "expert-maria",
};
const MARIA = {
  id: "expert-maria",
  name: "Maria",
  role: "Marketing",
  skills: [],
  workflows: [],
  is_template: false,
  is_archived: false,
} as unknown as Expert;

const LINE = /^Acme('s plan| has no plan)/;

beforeEach(() => {
  openCompany();
  server.use(
    getListExpertsMockHandler([MARIA]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([SCHEDULE]),
    getGetV2GetLibraryAgentsByIdsMockHandler200([WORKFLOW]),
    getGetV2ListLibraryAgentsMockHandler200({
      agents: [WORKFLOW],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 100,
      },
    }),
    getListCopilotSkillsMockHandler200([]),
    getGetV2ListOrganizationMembersMockHandler([]),
  );
});

afterEach(leaveCompany);

it.each(STOPPED)(
  "says once why no chat starts with Otto (%s)",
  async (state, reason) => {
    servePlan(state);
    render(<AutopilotPage />);

    expect(await screen.findAllByText(LINE)).toHaveLength(1);
    const chat = screen.getByRole("button", { name: "Chat" });
    expect(chat).toHaveProperty("disabled", true);
    expect(screen.queryByRole("link", { name: "Chat" })).toBeNull();
    await userEvent.hover(chat.parentElement!);
    expect((await screen.findByRole("tooltip")).textContent).toBe(reason);
  },
);

it.each([
  ["Basics", []],
  ["Schedules", ["Edit schedule"]],
  ["Workflows", ["Ask about this workflow"]],
  ["Skills", []],
])("starts nothing new under %s", async (tab, off) => {
  servePlan("ended");
  render(<AutopilotPage />);

  await screen.findByText(LINE);
  await userEvent.click(screen.getByRole("tab", { name: tab }));
  await waitFor(() =>
    expect(whatIsOff().map((name) => name.trim())).toEqual(["Chat", ...off]),
  );
});

it("leaves the chat on for somebody whose own AI connection runs it", async () => {
  servePlan("none", { hasOwnConnection: true });
  render(<AutopilotPage />);

  expect(
    await screen.findByText(/^Acme has no plan yet\. Workflows start/),
  ).toBeDefined();
  expect(screen.getByRole("link", { name: "Chat" })).toBeDefined();
});

it.each(RUNNING)("says nothing while the plan is %s", async (state) => {
  const asked = servePlan(state);
  const queryClient = new QueryClient();
  render(<AutopilotPage />, { queryClient });

  await untilPlanDrawn(asked, queryClient);
  expect(await screen.findByRole("link", { name: "Chat" })).toBeDefined();
  expect(screen.queryByText(LINE)).toBeNull();
});
