import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import {
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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

function renderEmptySession() {
  const Wrapper = withNuqsTestingAdapter({ searchParams: "" });
  return render(
    <Wrapper>
      <EmptySession
        createTeamId={null}
        onCreateTeamChange={() => {}}
        isTeamContextReady
        canSelectCreateTeam={false}
        isCreatingSession={false}
        onCreateSession={() => {}}
        onSend={vi.fn()}
      />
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
