import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  RUNNING,
  STOPPED,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getListExpertSetupItemsMockHandler,
  getListExpertsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";

import ExpertsPage from "../page";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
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
  setup_status: "failed",
  schedules_paused_at: new Date("2026-12-20T00:00:00Z"),
  is_archived: false,
  workflows: [],
};
const COMPUTER = window.innerWidth;

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

/** Every button that is off, by its name. Each has to say why. */
function whatIsOff() {
  return screen
    .getAllByRole<HTMLButtonElement>("button")
    .filter((button) => button.disabled)
    .map((button) => {
      expect(button.closest('[data-testid="read-only-reason"]')).not.toBeNull();
      return button.getAttribute("aria-label") ?? button.textContent;
    });
}

/** Otto's, and one's own expert's. */
function expectChatsOn() {
  const chats = screen.getAllByRole("button", { name: "Chat" });
  expect(chats).toHaveLength(2);
  for (const chat of chats) expect(chat).toHaveProperty("disabled", false);
}

/** Opens the page and waits until everything it asks for is answered. */
async function openSettled() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<ExpertsPage />, { queryClient });
  await screen.findByRole("button", { name: "Frankie actions" });
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

function theLine() {
  return screen.queryAllByRole("button", { name: /^Ask Nicholas/ });
}

beforeEach(() => {
  // The day the plan ended reads without its year in the same year only.
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-23T18:00:00Z"),
  });
  window.localStorage.clear();
  openCompany();
  server.use(
    getListExpertsMockHandler([FRANKIE]),
    getListExpertSetupItemsMockHandler([]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "member-nicholas",
        user_id: "user-nicholas",
        is_you: false,
        email: "nicholas@example.com",
        name: "Nicholas",
        is_owner: true,
        is_admin: true,
        is_billing_manager: false,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
    http.get("*/api/orgs/org-acme/workspaces/:teamID/experts", () =>
      HttpResponse.json({ detail: "Organizations are off" }, { status: 403 }),
    ),
  );
});

afterEach(() => {
  leaveCompany();
  setScreenWidth(COMPUTER);
  vi.useRealTimers();
});

describe("The Experts page of an organization whose plan has stopped", () => {
  it.each(STOPPED)(
    "starts nothing new (%s), and says why once",
    async (state, reason) => {
      servePlan(state);
      render(<ExpertsPage />);

      await screen.findByRole("button", { name: "Frankie actions" });
      await screen.findByRole("button", { name: /^Ask Nicholas/ });
      expect(whatIsOff()).toEqual([
        "Create an expert",
        "Hire expert",
        "Chat",
        "Retry setup",
        "Resume schedules",
        "Chat",
        "Install workflow",
      ]);
      expect(theLine()).toHaveLength(1);
      await userEvent.hover(screen.getAllByTestId("read-only-reason")[0]);
      expect((await screen.findAllByText(reason)).length).toBeGreaterThan(0);

      // Firing and the rest of the menu need no plan.
      expect(
        screen.getByRole("button", { name: "Frankie actions" }),
      ).toHaveProperty("disabled", false);
      expect(screen.getByRole("button", { name: "Edit Soul" })).toHaveProperty(
        "disabled",
        false,
      );
    },
  );

  it.each(RUNNING)("switches nothing off (%s)", async (state) => {
    servePlan(state);
    await openSettled();
    expect(screen.getByRole("link", { name: "Hire expert" })).toBeDefined();
    expectChatsOn();
    expect(whatIsOff()).toEqual([]);
    expect(theLine()).toEqual([]);
  });

  it("leaves chats on for somebody whose own AI connection runs them, without a plan", async () => {
    servePlan("none", { hasOwnConnection: true });
    await openSettled();

    expect(theLine()).toHaveLength(1);
    expectChatsOn();
    expect(whatIsOff()).toEqual([
      "Create an expert",
      "Hire expert",
      "Retry setup",
      "Resume schedules",
      "Install workflow",
    ]);
  });

  it("says the server's reason when it stops before a setup is tried again", async () => {
    const reason =
      "This organization's plan has ended, so you can't use this feature until it's renewed. Ask Mei to renew it.";
    servePlan("active");
    server.use(
      http.post("*/api/experts", () =>
        HttpResponse.json({ detail: reason }, { status: 402 }),
      ),
    );
    await openSettled();
    render(<Toaster />);

    await userEvent.click(screen.getByRole("button", { name: "Retry setup" }));
    expect(
      await screen.findByText("Hiring an expert needs an active plan"),
    ).toBeDefined();
    expect(screen.getByText(reason)).toBeDefined();
    expect(screen.queryByText("Could not retry setup")).toBeNull();
  });

  it("still leads to the Marketplace from an empty page", async () => {
    server.use(getListExpertsMockHandler([]));
    servePlan("ended");
    render(<ExpertsPage />);

    await screen.findByRole("button", { name: /^Ask Nicholas/ });
    const browse = await screen.findByRole("link", {
      name: "Browse the Marketplace",
    });
    expect(browse.getAttribute("href")).toBe("/marketplace");
    expect(whatIsOff()).toEqual([
      "Create an expert",
      "Hire expert",
      "Chat",
      "Create an expert",
    ]);
  });

  it("does the same in the rows of a phone", async () => {
    setScreenWidth(390);
    servePlan("ended");
    render(<ExpertsPage />);

    await screen.findByRole("button", { name: /^Ask Nicholas/ });
    await screen.findByRole("button", { name: "Chat with Frankie" });
    expect(whatIsOff()).toEqual([
      "Create an expert",
      "Hire expert",
      "Chat with Otto",
      "Chat with Frankie",
      "Retry setup",
      "Resume schedules",
    ]);
  });
});

// Onboarding hires somebody's first experts before they choose a plan.
it("switches nothing off for somebody on their own who has no plan yet", async () => {
  useOrgTeamStore.setState(({ orgs }) => ({
    orgs: orgs.map((org) => ({ ...org, name: "lee", isPersonal: true })),
    personalOrgID: "org-acme",
  }));
  servePlan("none");
  server.use(
    http.get("*/api/credits/subscription", () =>
      HttpResponse.json({ tier: "NO_TIER" }),
    ),
  );
  await openSettled();
  expect(screen.getByRole("link", { name: "Hire expert" })).toBeDefined();
  expectChatsOn();
  expect(whatIsOff()).toEqual([]);
  expect(theLine()).toEqual([]);
});
