import {
  ACME,
  PERSONAL,
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, test, vi } from "vitest";
import { CopilotPage } from "../CopilotPage";

// The plan banner above a chat tells of the chat's own organization, as its
// composer does, whichever organization is open in the app.

const chat = vi.hoisted(() => ({
  organizationId: "",
  newChatOrganizationId: "",
  isNewChatOrganizationPending: false,
  sessionId: "chat-1" as string | null,
}));

// The chat itself is stubbed: the page only needs its organization.
vi.mock("../components/ChatContainer/ChatContainer", () => ({
  ChatContainer: ({
    onPlanLineShownChange,
  }: {
    onPlanLineShownChange?: (isShown: boolean) => void;
  }) => (
    <div data-testid="chat-container">
      <button onClick={() => onPlanLineShownChange?.(true)}>
        Say it in the box
      </button>
      <button onClick={() => onPlanLineShownChange?.(false)}>
        Take it back
      </button>
    </div>
  ),
}));
vi.mock("../components/NotificationBanner/NotificationBanner", () => ({
  NotificationBanner: () => null,
}));
vi.mock(
  "@/components/layout/TopUpPrompt/LowCreditBanner/LowCreditBanner",
  () => ({ LowCreditBanner: () => null }),
);
vi.mock("../components/RateLimitResetDialog/RateLimitGate", () => ({
  RateLimitGate: () => null,
}));
vi.mock("../useIsMobile", () => ({
  useIsMobile: () => false,
}));
vi.mock("../components/ArtifactPanel/ArtifactPanel", () => ({
  ArtifactPanel: () => null,
}));
vi.mock("@/components/molecules/Sidebar/Sidebar", () => ({
  SidebarProvider: ({ children }: { children: React.ReactNode }) => (
    <div>{children}</div>
  ),
}));
vi.mock("../useCopilotPage", () => ({
  useCopilotPage: () => ({
    sessionId: chat.sessionId,
    sessionOrganizationId: chat.organizationId,
    chatOrganizationId: chat.newChatOrganizationId,
    isUsageOrganizationPending: chat.isNewChatOrganizationPending,
    sessionTeamId: null,
    messages: [],
    status: "ready",
    error: undefined,
    stop: vi.fn(),
    isReconnecting: false,
    createSession: vi.fn(),
    onSend: vi.fn(),
    isLoadingSession: false,
    isSessionError: false,
    isCreatingSession: false,
    isUploadingFiles: false,
    hasMoreMessages: false,
    isLoadingMore: false,
    loadMore: vi.fn(),
    turnStats: new Map(),
    rateLimitMessage: null,
    dismissRateLimit: vi.fn(),
    sessionDryRun: false,
  }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-a" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
// Flags off, so the chat host is the one that reads the stubbed page hook.
vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
}));

afterEach(() => {
  chat.isNewChatOrganizationPending = false;
  vi.useRealTimers();
});

function openChatIn(
  organizationId: string,
  sessionId: string | null = "chat-1",
  newChatOrganizationId = organizationId,
) {
  chat.organizationId = organizationId;
  chat.newChatOrganizationId = newChatOrganizationId;
  chat.sessionId = sessionId;
  render(
    <>
      <CopilotPage />
      <PlanStateProbe />
    </>,
  );
}

describe("the plan banner above a chat", () => {
  test("tells of Acme's grace days, for Acme's chat opened from the personal organization", async () => {
    workInAcme(planStatus({ state: "grace" }), { active: PERSONAL });
    openChatIn(ACME.id);

    expect(
      await screen.findByText(/^The plan ended on Jan 15\./),
    ).toBeDefined();
  });

  test("stays until the message box says it, and is back when it no longer does", async () => {
    workInAcme(planStatus({ state: "ended" }));
    openChatIn(ACME.id);
    const reason = `${READ_ONLY_REASON} Ask Dana to renew.`;
    expect(await screen.findByText(reason)).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Say it in the box" }));
    expect(screen.queryByTestId("org-plan-banner")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Take it back" }));
    expect(screen.getByText(reason)).toBeDefined();
  });

  test("says nothing over a personal chat while Acme, whose plan ended, is open", async () => {
    workInAcme(planStatus({ state: "ended" }));
    openChatIn(PERSONAL.id);

    // Acme's status is in, so a banner asking about Acme would show by now.
    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ended"),
    );
    expect(await screen.findByTestId("chat-container")).toBeDefined();
    expect(screen.queryByTestId("org-plan-banner")).toBeNull();
  });
});

describe("the plan banner on Home", () => {
  test.each(["ending", "grace", "ended"] as const)(
    "is not there for a plan that is %s, which Home tells of itself",
    async (state) => {
      workInAcme(planStatus({ state, can_renew: true }));
      openChatIn(ACME.id, null);

      await waitFor(() =>
        expect(screen.getByTestId("plan-state").textContent).toBe(state),
      );
      expect(await screen.findByTestId("chat-container")).toBeDefined();
      expect(screen.queryByTestId("org-plan-banner")).toBeNull();
    },
  );

  test("is there for a new chat with an expert from another organization", async () => {
    workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
    openChatIn(ACME.id, null, PERSONAL.id);

    expect(
      await screen.findByText(`${READ_ONLY_REASON} Ask Dana to renew.`),
    ).toBeDefined();
  });

  test("waits until it is known where an expert's chat runs", async () => {
    workInAcme(planStatus({ state: "ended" }));
    chat.isNewChatOrganizationPending = true;
    openChatIn(ACME.id, null, PERSONAL.id);

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ended"),
    );
    expect(await screen.findByTestId("chat-container")).toBeDefined();
    expect(screen.queryByTestId("org-plan-banner")).toBeNull();
  });
});
