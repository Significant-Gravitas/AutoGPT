import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CopilotTenantScopeProvider } from "../../../CopilotTenantScopeContext";
import { EmptySession } from "../EmptySession";

const PLAN_ENDED_HINT = "New chats start again when the plan is renewed";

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
// `searchParams` and `probedOrganizationId`: the page's address, and whose
// plan state the probe shows.
function renderEmptySession(
  chatOrganizationId?: string,
  {
    searchParams = "",
    probedOrganizationId,
  }: { searchParams?: string; probedOrganizationId?: string } = {},
) {
  const Wrapper = withNuqsTestingAdapter({ searchParams });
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
      <PlanStateProbe organizationId={probedOrganizationId} />
    </Wrapper>,
  );
}

// An expert the person hired into whichever organization lists it.
const MAYA = {
  id: "3f8b0f7e-9f30-4a3b-a6a1-000000000001",
  name: "Maya",
  avatar_url: null,
  color: null,
  role: "Marketing",
  job_title: null,
  is_archived: false,
  autopilot_mode: null,
  created_at: new Date("2026-12-01T00:00:00Z"),
};

function chatInput() {
  return screen.getByRole("textbox") as HTMLTextAreaElement;
}

describe("Otto's chat input", () => {
  it("is off and says why once the organization's plan ended", async () => {
    workInAcme(planStatus({ state: "ended" }));
    renderEmptySession();

    const input = await screen.findByPlaceholderText(PLAN_ENDED_HINT);
    expect((input as HTMLTextAreaElement).disabled).toBe(true);
  });

  it("takes messages before the end date", async () => {
    workInAcme(planStatus({ state: "ending", can_renew: true }));
    renderEmptySession();

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ending"),
    );
    const input = await screen.findByPlaceholderText("What should we work on?");
    expect((input as HTMLTextAreaElement).disabled).toBe(false);
  });
});

describe("Otto's chat input follows the chat's own organization", () => {
  it("is off for a chat made in an organization whose plan ended, while another is open", async () => {
    workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
    renderEmptySession(ACME.id);

    const input = await screen.findByPlaceholderText(PLAN_ENDED_HINT);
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

describe("a new chat with an expert answers for the organization the expert was hired into", () => {
  it("takes messages for an expert of the open personal organization, wherever an Otto chat would go", async () => {
    // Otto's chat would be made in Acme, whose plan ended; Maya works in the
    // personal organization open in the app, which lists her.
    workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
    server.use(getListExpertIdentitiesMockHandler([MAYA]));
    renderEmptySession(ACME.id, {
      searchParams: `?expertId=${MAYA.id}`,
      probedOrganizationId: ACME.id,
    });

    expect((await screen.findAllByText("Maya")).length).toBeGreaterThan(0);
    // Acme's status is in, so a composer asking about Acme would be off.
    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ended"),
    );
    expect(chatInput().disabled).toBe(false);
    expect(chatInput().placeholder).not.toBe(PLAN_ENDED_HINT);
  });

  it("is off for an expert of Acme, whose plan ended, wherever an Otto chat would go", async () => {
    workInAcme(planStatus({ state: "ended" }));
    server.use(getListExpertIdentitiesMockHandler([MAYA]));
    renderEmptySession(PERSONAL.id, { searchParams: `?expertId=${MAYA.id}` });

    expect((await screen.findAllByText("Maya")).length).toBeGreaterThan(0);
    await waitFor(() => expect(chatInput().disabled).toBe(true));
    expect(chatInput().placeholder).toBe(PLAN_ENDED_HINT);
  });
});
