import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { mariaNeeds, serveNeeds } from "@/tests/integrations/team-expert-needs";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import TeamExpertPage from "../page";
import {
  EXPERT_URL,
  MANAGER,
  MEMBER,
  serveExpert,
  serveTeam,
} from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const plan = vi.hoisted(() => ({ isReadOnly: false }));
vi.mock("@/services/org-team/useOrgPlanStatus", () => ({
  useOrgPlanStatus: () => plan,
}));

const BY_BUDGET = mariaNeeds(
  "resume",
  "Maria is paused",
  "Weekly budget reached: 2000 of 2000 credits.",
);
const BY_NADIA = mariaNeeds(
  "resume",
  "Maria is paused",
  "Nadia paused it, from outside the team.",
  { paused_by_a_person: true },
);

let needs: HomeAttentionItem[];
let resumed: number;

function servePaused(permissions: TeamExpertPermissions = MANAGER) {
  serveExpert(permissions, { paused_at: new Date("2026-12-28T00:00:00Z") });
}

function renderPage() {
  render(
    <NuqsTestingAdapter hasMemory>
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  openCompany();
  plan.isReadOnly = false;
  needs = [];
  resumed = 0;
  serveTeam();
  serveNeeds(() => needs);
  server.use(
    http.get(`${EXPERT_URL}/routines`, () =>
      HttpResponse.json({ routines: [], permissions: MANAGER }),
    ),
    http.get(`${EXPERT_URL}/runs`, () =>
      HttpResponse.json({ runs: [], has_more: false, next_before: null }),
    ),
    http.post(`${EXPERT_URL}/resume`, () => {
      resumed += 1;
      needs = [];
      serveExpert();
      return HttpResponse.json({});
    }),
  );
});

afterEach(leaveCompany);

const findCards = () => screen.findByRole("region", { name: "Needs you" });

describe("What a team's expert needs, on its page", () => {
  it("resumes at once after its weekly budget paused it", async () => {
    needs = [BY_BUDGET];
    servePaused();
    renderPage();
    const cards = await findCards();
    expect(within(cards).getByText("Waiting")).toBeDefined();
    expect(
      within(cards).getByText(
        "Resume lets Maria work again for everyone in Design, and the limits count from zero.",
      ),
    ).toBeDefined();
    // The card's is the only one.
    await userEvent.click(screen.getByRole("button", { name: /^Resume/ }));
    expect(await screen.findByText("Resumed")).toBeDefined();
    expect(resumed).toBe(1);
    await waitFor(() =>
      expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull(),
    );
    // The expert was read again too.
    expect(await screen.findByRole("button", { name: "Pause" })).toBeDefined();
  });

  it("asks first after a person's pause", async () => {
    needs = [BY_NADIA];
    servePaused();
    renderPage();
    const cards = await findCards();
    expect(within(cards).queryByText("Waiting")).toBeNull();
    expect(within(cards).queryByText(/^Resume lets/)).toBeNull();
    await userEvent.click(
      within(cards).getByRole("button", { name: /^Resume/ }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Resume Maria?" });
    expect(dialog.textContent).toContain(
      "Nadia paused it, from outside the team. Once resumed,",
    );
    expect(resumed).toBe(0);
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Resume" }),
    );
    expect(await screen.findByText("Resumed")).toBeDefined();
    expect(resumed).toBe(1);
  });

  it("shows only what this expert needs, in Home's order", async () => {
    needs = [
      mariaNeeds(
        "approve_more",
        "Maria needs approval to spend more",
        "It has used 1200 credits, and works on past 1000 only with approval.",
      ),
      mariaNeeds("resume", "Sam is paused", "Nadia paused it.", {
        expert_id: "sam",
      }),
      mariaNeeds(
        "take_over",
        "“Links” needs someone responsible",
        "Maria has stopped doing it.",
        { routine_id: "links" },
      ),
    ];
    serveExpert();
    renderPage();
    const cards = await findCards();
    expect(
      within(cards)
        .getAllByRole("button")
        .map((button) => button.getAttribute("aria-label")),
    ).toEqual([
      "Approve more: Maria needs approval to spend more",
      "Take it over: “Links” needs someone responsible",
    ]);
  });

  it("can still resume when Home's list can't be read, and asks", async () => {
    server.use(
      http.get("*/api/home", () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    servePaused();
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Resume" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Resume Maria?" });
    expect(within(dialog).getByText(/^Once resumed,/)).toBeDefined();
    expect(resumed).toBe(0);
  });

  it("tells a member who can resume it", async () => {
    servePaused(MEMBER);
    renderPage();
    expect(
      await screen.findByText(
        "Maria is paused. Nadia Rahman can resume Maria.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Resume/ })).toBeNull();
  });

  it("offers nothing once the plan has ended", async () => {
    plan.isReadOnly = true;
    needs = [BY_BUDGET];
    servePaused();
    renderPage();
    const resume = within(await findCards()).getByRole("button", {
      name: /^Resume/,
    });
    expect(resume.hasAttribute("disabled")).toBe(true);
  });
});
