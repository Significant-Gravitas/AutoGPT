import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import {
  getGetV2GetExpertComputerMockHandler,
  getGetExpertMockHandler,
  getListExpertCredentialsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getListCopilotSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import ExpertDetailPage from "../page";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/experts/expert-frankie",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ expertId: "expert-frankie" }),
}));

const FRANKIE: Expert = {
  id: "expert-frankie",
  name: "Frankie",
  avatar_url: null,
  role: "Ops",
  job_title: "Executive Assistant",
  tagline: null,
  bio: null,
  skills: [],
  identity: "",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: "template-frankie",
  schedules_paused_at: new Date("2026-12-20T00:00:00Z"),
  is_archived: false,
  weekly_budget: 5000,
  weekly_spend: 1250,
  workflows: [
    {
      id: "workflow-1",
      store_listing_version_id: null,
      library_agent_id: "library-1",
      graph_id: "graph-1",
      name: "Inbox triage",
      description: null,
    },
  ],
};
const ON_TOP = ["Chat", "Reset weekly spend", "Resume schedules"];

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-23T18:00:00Z"),
  });
  openCompany();
  server.use(
    getGetExpertMockHandler(FRANKIE),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListCopilotSkillsMockHandler200([]),
    getListExpertCredentialsMockHandler([]),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.get("*/api/chat/sessions", () =>
      HttpResponse.json({ sessions: [], total: 0 }),
    ),
    getGetV2GetExpertComputerMockHandler({
      owner_kind: "expert",
      owner_id: "expert-frankie",
      e2b_active: true,
      box: null,
    }),
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "member-nina",
        user_id: "user-nina",
        is_you: false,
        email: "nina@example.com",
        name: "Nina",
        is_owner: true,
        is_admin: true,
        is_billing_manager: false,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
  );
});

afterEach(() => {
  leaveCompany();
  vi.useRealTimers();
});

/** Opens the page on a tab with the plan in this state, and waits until the plan
 *  was asked for and everything is answered. */
async function openTab(
  tab: string,
  ...[state, options]: Parameters<typeof servePlan>
) {
  const asked = servePlan(state, options);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<ExpertDetailPage />, { queryClient });
  await userEvent.click(await screen.findByRole("tab", { name: tab }));
  await waitFor(() => {
    expect(asked).toHaveBeenCalled();
    expect(queryClient.isFetching()).toBe(0);
  });
  return queryClient;
}

it.each(STOPPED)(
  "says once why new work is off (%s)",
  async (state, reason) => {
    await openTab("Overview", state);

    // What the chats run on is asked for only once the plan is known.
    await waitFor(() =>
      expect(whatIsOff()).toEqual([...ON_TOP, "Start a chat"]),
    );
    expect(screen.getAllByRole("button", { name: /^Ask Nina/ })).toHaveLength(
      1,
    );
    await userEvent.hover(screen.getAllByTestId("read-only-reason")[0]);
    expect((await screen.findAllByText(reason)).length).toBeGreaterThan(0);
    for (const name of ["Edit Soul", "Edit budget"])
      expect(screen.getByRole("button", { name })).toHaveProperty(
        "disabled",
        false,
      );
  },
);

it.each([
  ["Schedules", ["Create schedule", "Create schedule"]],
  ["Workflows", ["Install workflow", "Ask about this workflow"]],
  ["Computer", ["Turn on screen"]],
  ["Integrations", ["Use existing", "Add integration", "Add integration"]],
  ["Skills", ["Add skill", "Add skill"]],
  ["Settings", []],
])("starts nothing new under %s", async (tab, off) => {
  await openTab(tab, "ended");
  expect(whatIsOff()).toEqual([...ON_TOP, ...off]);
});

it("draws and uploads no picture, and still takes one", async () => {
  await openTab("Settings", "ended");
  await userEvent.click(
    screen.getByRole("button", { name: "Change Frankie's appearance" }),
  );
  await screen.findByRole("button", { name: "Use this avatar" });
  expect(whatIsOff()).toEqual(["Upload a picture", "Regenerate"]);
});

it("switches nothing off while the plan runs", async () => {
  await openTab("Settings", "active");
  expect(whatIsOff()).toEqual([]);
  expect(screen.queryByRole("button", { name: /^Ask Nina/ })).toBeNull();
});

it("leaves chats on for somebody whose own AI connection runs them", async () => {
  const queryClient = await openTab("Overview", "none", {
    hasOwnConnection: true,
  });
  await waitFor(() =>
    expect(
      queryClient
        .getQueryCache()
        .getAll()
        .filter(({ state }) => state.status === "success")
        .map(({ queryKey }) => queryKey[0]),
    ).toContain("/api/chat/connections"),
  );
  expect(whatIsOff()).toEqual(["Reset weekly spend", "Resume schedules"]);
});
