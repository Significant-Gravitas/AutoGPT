import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { act, render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it } from "vitest";
import { useCopilotUIStore } from "../../../../store";
import { ConnectionPicker } from "../ConnectionPicker/ConnectionPicker";
import { deploymentOffer, openPicker } from "./maxUpgradeFixtures";

const TEAM_LOCK =
  "Your team's plan doesn't include Advanced. Ask your organization's owner about adding it.";

function offerLocked(reason: string | null) {
  const offer = deploymentOffer();
  return {
    ...offer,
    tiers: offer.tiers.map((tier) =>
      tier.tier === "advanced"
        ? { ...tier, selectable: !reason, lock_reason: reason }
        : tier,
    ),
  };
}

function open(organization: typeof ACME) {
  useOrgTeamStore.setState({
    activeOrgID: organization.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
}

beforeEach(() => {
  useCopilotUIStore.setState({
    copilotLlmAuth: null,
    copilotLlmModel: "standard",
  });
  server.use(
    http.get("*/api/chat/connections", ({ request }) =>
      HttpResponse.json({
        offers: [
          offerLocked(
            request.headers.get("X-Org-Id") === ACME.id ? TEAM_LOCK : null,
          ),
        ],
      }),
    ),
  );
});

afterEach(() => {
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

it("asks again when the organization changes, and in a team names its plan, not a personal one", async () => {
  open(PERSONAL);
  render(<ConnectionPicker />);
  await openPicker();
  const own = await screen.findByRole("radio", { name: /^Advanced/ });
  expect(own.getAttribute("aria-disabled")).toBeNull();

  act(() => open(ACME));
  await openPicker();

  expect(await screen.findByText(TEAM_LOCK)).toBeDefined();
  const inTeam = screen.getByRole("radio", { name: /^Advanced/ });
  expect(inTeam.getAttribute("aria-disabled")).toBe("true");
  expect(screen.queryByText(/Max|See plans/)).toBeNull();

  act(() => open(PERSONAL));

  const back = await screen.findByRole("radio", { name: /^Advanced/ });
  expect(back.getAttribute("aria-disabled")).toBeNull();
  expect(screen.queryByText(TEAM_LOCK)).toBeNull();
});

it("falls back to Balanced in the team only, keeping the person's Advanced for their own chats", async () => {
  useCopilotUIStore.getState().setCopilotLlmModel("advanced");
  open(ACME);
  render(<ConnectionPicker />);

  expect(
    await screen.findByRole("button", { name: /^Model tier Balanced/ }),
  ).toBeDefined();
  await openPicker();
  await userEvent.click(screen.getByRole("radio", { name: /^Balanced/ }));

  act(() => open(PERSONAL));

  expect(
    await screen.findByRole("button", {
      name: /^Model tier Advanced/,
      hidden: true,
    }),
  ).toBeDefined();
  expect(window.localStorage.getItem("copilot-model")).toBe("advanced");
});
