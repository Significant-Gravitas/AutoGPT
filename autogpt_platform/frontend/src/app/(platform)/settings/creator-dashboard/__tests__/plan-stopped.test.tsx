import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListMySubmissionsMockHandler } from "@/app/api/__generated__/endpoints/store/store.msw";
import type { StoreSubmission } from "@/app/api/__generated__/models/storeSubmission";
import { SubmissionStatus } from "@/app/api/__generated__/models/submissionStatus";
import {
  servePlan,
  STOPPED,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import SettingsCreatorDashboardPage from "../page";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" }, isUserLoading: false }),
}));

const ENTRY = {
  listing_id: "listing-1",
  user_id: "user-1",
  slug: "invoice-chaser",
  listing_version_id: "version-1",
  listing_version: 1,
  graph_id: "graph-1",
  graph_version: 1,
  name: "Invoice chaser",
  sub_heading: "Chases what is late",
  description: "",
  instructions: null,
  categories: [],
  image_urls: [],
  video_url: null,
  agent_output_demo_url: null,
  submitted_at: new Date("2026-12-01T00:00:00Z"),
  changes_summary: null,
  status: SubmissionStatus.PENDING,
  run_count: 0,
  review_count: 0,
  review_avg_rating: 0,
} as unknown as StoreSubmission;

beforeEach(() => {
  openCompany();
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    getGetV2ListMySubmissionsMockHandler({
      submissions: [ENTRY],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    } as never),
  );
});

afterEach(leaveCompany);

async function open(state: Parameters<typeof servePlan>[0]) {
  const queryClient = new QueryClient();
  const asked = servePlan(state);
  render(<SettingsCreatorDashboardPage />, { queryClient });
  await untilPlanDrawn(asked, queryClient);
}

it.each(STOPPED)("publishes and edits nothing (%s)", async (state, reason) => {
  await open(state);

  const line = screen.getByText(/^Acme('s plan| has no plan)/);
  expect(line.textContent).toContain(
    state === "ended" ? "It's read-only" : "Workflows can be submitted",
  );
  expect(
    screen.getByRole("button", { name: "Submit workflow" }),
  ).toHaveProperty("disabled", true);
  expect(screen.queryByRole("button", { name: "Publish Workflow" })).toBeNull();
  // The row of a computer, and that of a phone.
  const menus = screen.getAllByTestId("submission-actions");
  expect(menus).toHaveLength(2);
  for (const menu of menus) {
    await userEvent.click(menu);
    const edit = await screen.findByRole("menuitem", {
      name: /^Edit details/,
    });
    expect(edit.getAttribute("aria-disabled")).toBe("true");
    expect(edit.textContent).toContain(reason);
    expect(
      screen
        .getByRole("menuitem", { name: "Delete" })
        .getAttribute("aria-disabled"),
    ).not.toBe("true");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
  }
});

it("switches nothing off while the plan runs", async () => {
  await open("active");
  expect(screen.getByRole("button", { name: "Submit workflow" })).toBeDefined();
  expect(whatIsOff(["Previous", "Next", "1"])).toEqual([]);
});
