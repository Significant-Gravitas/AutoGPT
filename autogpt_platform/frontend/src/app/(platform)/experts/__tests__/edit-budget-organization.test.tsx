import {
  getGetExpertResponseMock200,
  getListExpertCredentialsMockHandler,
  getListExpertPodsMockHandler,
  getListExpertSetupItemsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, expect, test } from "vitest";
import TeamPage from "../page";

const orgTeamState = useOrgTeamStore.getState();
afterEach(() => useOrgTeamStore.setState(orgTeamState, true));

test.each([
  ["an organization", ACME],
  ["the personal account", PERSONAL],
])("saves the budget to %s that is open", async (_name, open) => {
  const saves: { organization: string | null; body: unknown }[] = [];
  let budget = 5000;
  // Each account has a Maria of its own; only the open one's budget changes.
  function maria(organization: string | null) {
    return getGetExpertResponseMock200({
      id: "expert-maria",
      name: "Maria",
      organization_id: organization,
      team_id: null,
      is_template: false,
      is_archived: false,
      avatar_url: null,
      workflows: [],
      skills: [],
      weekly_budget: organization === open.id ? budget : 9900,
      weekly_spend: 1200,
      daily_budget: null,
      daily_spend: 0,
      five_hour_budget: null,
      five_hour_spend: 0,
      // A setup that is under way makes the page poll, which would hide a list
      // that a save doesn't refresh.
      setup_status: "ready",
    });
  }
  server.use(
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertPodsMockHandler([]),
    getListExpertCredentialsMockHandler([]),
    getListExpertSetupItemsMockHandler([]),
    http.get("*/api/experts", ({ request }) =>
      HttpResponse.json([maria(request.headers.get("X-Org-Id"))]),
    ),
    http.patch("*/api/experts/expert-maria/budget", async ({ request }) => {
      const organization = request.headers.get("X-Org-Id");
      saves.push({ organization, body: await request.json() });
      if (organization === open.id) budget = 2500;
      return HttpResponse.json(maria(organization));
    }),
  );
  useOrgTeamStore.setState({
    activeOrgID: open.id,
    activeTeamID: null,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });

  const user = userEvent.setup();
  render(<TeamPage />);
  expect(await screen.findByText("$12 / $50")).toBeDefined();

  fireEvent.pointerDown(screen.getByTestId("expert-card-actions"), {
    button: 0,
  });
  fireEvent.click(await screen.findByRole("menuitem", { name: "Edit budget" }));
  const dialog = await screen.findByRole("dialog", { name: "Budget limits" });
  const input = within(dialog).getByRole("textbox", { name: "Weekly budget" });
  await user.clear(input);
  await user.type(input, "25");
  await user.click(within(dialog).getByRole("button", { name: "Save budget" }));

  await waitFor(() =>
    expect(saves).toEqual([
      { organization: open.id, body: { weekly_budget: 2500 } },
    ]),
  );
  expect(await screen.findByText("$12 / $25")).toBeDefined();
});
