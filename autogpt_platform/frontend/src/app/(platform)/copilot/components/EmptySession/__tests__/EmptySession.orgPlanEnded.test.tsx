import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CopilotTenantScopeProvider } from "../../../CopilotTenantScopeContext";
import { EmptySession } from "../EmptySession";

// Otto's chat input in an organization whose plan has ended: read-only, and
// the input itself says why.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: () => false,
    useFlagStatus: () => ({ enabled: false, ready: true }),
  };
});

beforeEach(() => {
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
  );
});

afterEach(() => {
  vi.useRealTimers();
});

// `chatOrganizationId`: the organization the new chat would be made in, as
// the chat page gives it, when it isn't the one open in the navigation.
function renderEmptySession(chatOrganizationId?: string) {
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  const session = (
    <EmptySession
      createTeamId={null}
      onCreateTeamChange={() => {}}
      isTeamContextReady
      canSelectCreateTeam={false}
      isCreatingSession={false}
      onCreateSession={() => {}}
      onSend={vi.fn()}
    />
  );
  return render(
    <Wrapper>
      {chatOrganizationId ? (
        <CopilotTenantScopeProvider
          organizationId={chatOrganizationId}
          teamId={null}
        >
          {session}
        </CopilotTenantScopeProvider>
      ) : (
        session
      )}
      <PlanStateProbe />
    </Wrapper>,
  );
}

describe("Otto's chat input", () => {
  it("is off and says why once the organization's plan ended", async () => {
    workInAcme(planStatus({ state: "ended" }));
    renderEmptySession();

    const input = await screen.findByPlaceholderText(READ_ONLY_REASON);
    expect((input as HTMLTextAreaElement).disabled).toBe(true);
  });

  it("takes messages before the end date", async () => {
    workInAcme(planStatus({ state: "ending", can_renew: true }));
    renderEmptySession();

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ending"),
    );
    const input = await screen.findByPlaceholderText(/What's your role/);
    expect((input as HTMLTextAreaElement).disabled).toBe(false);
  });
});

describe("Otto's chat input follows the chat's own organization", () => {
  it("is off for a chat made in an organization whose plan ended, while another is open", async () => {
    workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
    renderEmptySession(ACME.id);

    const input = await screen.findByPlaceholderText(READ_ONLY_REASON);
    expect((input as HTMLTextAreaElement).disabled).toBe(true);
  });

  it("takes messages for a chat made elsewhere while that organization is open", async () => {
    workInAcme(planStatus({ state: "ended" }));
    renderEmptySession(PERSONAL.id);

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ended"),
    );
    const input = await screen.findByPlaceholderText(/What's your role/);
    expect((input as HTMLTextAreaElement).disabled).toBe(false);
  });
});
