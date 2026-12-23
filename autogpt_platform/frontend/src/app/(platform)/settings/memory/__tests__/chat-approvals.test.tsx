import { folder } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it } from "vitest";
import { renderMemoryPage, setupMemoryChat } from "./chat-test-helpers";

const orgTeamState = useOrgTeamStore.getState();
beforeEach(setupMemoryChat);
afterEach(() => useOrgTeamStore.setState(orgTeamState, true));

it("shows a card waiting in the memory chat of an organization", async () => {
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    activeTeamID: null,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  server.use(
    http.get("*/api/review/session/:id/answered", () => HttpResponse.json([])),
    // The server knows the chat only in a request that names its organization.
    http.get("*/api/review/session/:id", ({ request }) =>
      request.headers.get("X-Org-Id") === ACME.id
        ? HttpResponse.json([folder("a", "Q3 reports")])
        : HttpResponse.json(
            { detail: "Chat session not found" },
            { status: 404 },
          ),
    ),
  );
  renderMemoryPage();
  await userEvent
    .setup()
    .click(await screen.findByRole("button", { name: "View my summary" }));

  const panel = await screen.findByRole("complementary", {
    name: "Memory chat panel",
  });
  expect(
    await within(panel).findByRole("heading", {
      name: "Create library folder Q3 reports",
    }),
  ).toBeDefined();
});
