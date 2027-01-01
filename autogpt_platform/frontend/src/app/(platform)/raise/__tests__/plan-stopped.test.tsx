import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  RUNNING,
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { EMPTY_DRAFT } from "../helpers";
import RaisePage from "../page";
import { useRaiseSubmission } from "../useRaiseSubmission";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, user: { id: "user-1" } }),
}));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/raise",
  useSearchParams: () => new URLSearchParams(),
}));

beforeEach(() => {
  window.sessionStorage.clear();
  window.localStorage.clear();
  openCompany();
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    http.get("*/api/skills", () => HttpResponse.json([])),
  );
});

afterEach(leaveCompany);

it.each(STOPPED)("asks nobody anything for nothing (%s)", async (state) => {
  servePlan(state);
  render(<RaisePage />);

  expect(await screen.findByText(/^Acme('s plan| has no plan)/)).toBeDefined();
  await screen.findByRole("button", { name: /^Create Expert/ });
  expect(whatIsOff(["Back"])).toEqual(["Create Expert"]);
});

it.each(RUNNING)("starts while the plan is %s", async (state) => {
  const queryClient = new QueryClient();
  const asked = servePlan(state);
  render(<RaisePage />, { queryClient });
  await waitFor(() => {
    expect(asked).toHaveBeenCalled();
    expect(queryClient.isFetching()).toBe(0);
  });

  const start = await screen.findByRole("button", { name: /^Create Expert/ });
  expect(start).toHaveProperty("disabled", false);
  expect(screen.queryByText(/^Acme('s plan| has no plan)/)).toBeNull();
});

function Create() {
  const { finish } = useRaiseSubmission("user-1");
  const draft = { ...EMPTY_DRAFT, name: "Maria" };
  const kit = { weeklyBudget: null, attachments: [] };
  return (
    <>
      <button onClick={() => finish(draft, kit)}>Create Maria</button>
      <Toaster />
    </>
  );
}

it("says what the organization it was sent in answered, with another place open by then", async () => {
  const ACME_REFUSES = "Acme's plan was canceled. Its owner can start one.";
  const sentIn = vi.fn();
  const [acme] = useOrgTeamStore.getState().orgs;
  const home = { ...acme, id: "org-me", name: "Sam", isPersonal: true };
  useOrgTeamStore.setState({ orgs: [acme, home], personalOrgID: home.id });
  server.use(
    http.post("*/api/experts/raise", ({ request }) => {
      sentIn(request.headers.get("X-Org-Id"));
      useOrgTeamStore.setState({ activeOrgID: home.id });
      return HttpResponse.json({ detail: ACME_REFUSES }, { status: 402 });
    }),
  );
  render(<Create />);

  fireEvent.click(screen.getByRole("button", { name: "Create Maria" }));

  expect(
    await screen.findByText("Couldn't create Maria. Your answers are kept."),
  ).toBeDefined();
  expect(screen.getByText(ACME_REFUSES)).toBeDefined();
  expect(sentIn).toHaveBeenCalledWith("org-acme");
  expect(screen.queryByText(/Choose one to continue|whoever runs/)).toBeNull();
});
