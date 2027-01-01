import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  RUNNING,
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

import RaisePage from "../page";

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
  await screen.findByRole("button", { name: /Create Expert/ });
  expect(whatIsOff(["Back"])).toEqual(["Create Expert"]);
});

it.each(RUNNING)("starts while the plan is %s", async (state) => {
  servePlan(state);
  render(<RaisePage />);

  const start = await screen.findByRole("button", { name: /Create Expert/ });
  expect(start).toHaveProperty("disabled", false);
  expect(screen.queryByText(/^Acme('s plan| has no plan)/)).toBeNull();
});
