import { CopilotTenantScopeProvider } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, expect, it } from "vitest";
import { QueueBadge } from "../QueueBadge";

const orgTeamState = useOrgTeamStore.getState();
afterEach(() => useOrgTeamStore.setState(orgTeamState, true));

it("cancels in the chat's organization, whichever one is open", async () => {
  useOrgTeamStore.setState({ activeOrgID: PERSONAL.id, isLoaded: true });
  const cancelledIn: (string | null)[] = [];
  server.use(
    http.post("*/api/chat/sessions/chat-1/cancel", ({ request }) => {
      cancelledIn.push(request.headers.get("X-Org-Id"));
      return HttpResponse.json({ cancelled: true });
    }),
  );
  render(
    <CopilotTenantScopeProvider organizationId={ACME.id} teamId={null}>
      <QueueBadge sessionID="chat-1" />
    </CopilotTenantScopeProvider>,
  );

  await userEvent.click(
    screen.getByRole("button", { name: "Cancel queued task" }),
  );

  await waitFor(() => expect(cancelledIn).toEqual([ACME.id]));
});
