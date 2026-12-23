import {
  CONTINUED,
  serveChatAwaitingApproval,
} from "@/app/(platform)/copilot/__tests__/continued-turn-helpers";
import { folder } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { useHeldAnswersStore } from "@/app/(platform)/copilot/components/ApprovalQueue/heldAnswersStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it } from "vitest";
import { renderMemoryPage, setupMemoryChat } from "./chat-test-helpers";

const CHAT = "memory-paywall-test-session";
const orgTeamState = useOrgTeamStore.getState();
beforeEach(setupMemoryChat);
afterEach(() => {
  useHeldAnswersStore.setState({ answers: {} });
  useOrgTeamStore.setState(orgTeamState, true);
});

it.each([
  ["an organization", ACME],
  ["the person's own", PERSONAL],
])(
  "a card in the memory chat of %s shows, and answering it goes on with the reply",
  async (_where, open) => {
    useOrgTeamStore.setState({
      activeOrgID: open.id,
      activeTeamID: null,
      personalOrgID: PERSONAL.id,
      orgs: [PERSONAL, ACME],
      isLoaded: true,
    });
    const chat = serveChatAwaitingApproval({
      id: CHAT,
      organizationId: open.id,
      isNew: true,
    });
    let waiting = [
      {
        ...folder("a", "Q3 reports"),
        session_id: CHAT,
        organization_id: open.id,
        team_id: null,
      },
    ];
    server.use(
      http.get(`*/api/review/session/${CHAT}/answered`, () =>
        HttpResponse.json([]),
      ),
      // The server knows the chat only in a request that names its organization.
      http.get(`*/api/review/session/${CHAT}`, ({ request }) =>
        request.headers.get("X-Org-Id") === open.id
          ? HttpResponse.json(waiting)
          : HttpResponse.json(
              { detail: "Chat session not found" },
              { status: 404 },
            ),
      ),
      http.post("*/api/review/action", () => {
        waiting = [];
        chat.startTurn();
        return HttpResponse.json({
          approved_count: 1,
          rejected_count: 0,
          failed_count: 0,
          awaiting_other_cards: false,
        });
      }),
    );
    renderMemoryPage();
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "View my summary" }),
    );

    const panel = await screen.findByRole("complementary", {
      name: "Memory chat panel",
    });
    await within(panel).findByRole("heading", {
      name: "Create library folder Q3 reports",
    });
    await chat.whenSettled();
    await user.click(within(panel).getByRole("button", { name: "Approve" }));

    expect(await within(panel).findByText(CONTINUED)).toBeDefined();
  },
);
