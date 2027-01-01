import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getListExpertsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV2ListLibraryAgentsMockHandler200 } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getListCopilotSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  RUNNING,
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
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

const LINE = /^Acme('s plan| has no plan)/;

beforeEach(() => {
  openCompany();
  server.use(
    getListExpertsMockHandler([]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetV2ListLibraryAgentsMockHandler200({
      agents: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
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
  render(<AutopilotPage />);

  await waitFor(() => expect(asked).toHaveBeenCalled());
  expect(await screen.findByRole("link", { name: "Chat" })).toBeDefined();
  expect(screen.queryByText(LINE)).toBeNull();
});
