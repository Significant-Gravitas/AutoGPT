import { getGetHomeDashboardMockHandler } from "@/app/api/__generated__/endpoints/home/home.msw";
import { server } from "@/mocks/mock-server";
import {
  leaveCompany,
  turnOnOrganizations,
} from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { HomeRecap } from "../components/HomeRecap/HomeRecap";
import { ada, makeDashboard } from "./heldItems";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { user_metadata: { preferred_name: "Sam" } } }),
}));

beforeEach(turnOnOrganizations);
afterEach(leaveCompany);

// Where the menu says "Experts", Home says it too, also on your own.
test("Home calls your experts what the menu calls them, with nobody hired", async () => {
  server.use(
    getGetHomeDashboardMockHandler({
      ...makeDashboard([]),
      agents: [],
      upcoming_tasks: [],
      team: { total: 0, ready: 0, working: 0, needs_attention: 0 },
    }),
  );
  render(<HomeRecap />);

  expect(
    await screen.findByRole("heading", { name: "Your experts" }),
  ).toBeDefined();
  expect(screen.getByText("No experts yet")).toBeDefined();
  expect(
    screen.getByText("Your experts are ready when you are."),
  ).toBeDefined();
});

test("Home's tile leads to your experts", async () => {
  server.use(
    getGetHomeDashboardMockHandler({
      ...makeDashboard([]),
      team: { total: 1, ready: 1, working: 0, needs_attention: 0 },
      agents: [{ expert: ada, status: "ready", detail: "Ready" }],
    }),
  );
  render(<HomeRecap />);

  const link = await screen.findByRole("link", { name: "See your experts" });
  expect(link.getAttribute("href")).toBe("/experts");
});
