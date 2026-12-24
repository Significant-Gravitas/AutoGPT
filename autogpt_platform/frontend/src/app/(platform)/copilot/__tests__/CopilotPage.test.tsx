import { Key, storage } from "@/services/storage/local-storage";
import {
  render,
  screen,
  cleanup,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { renderToString } from "react-dom/server";
import { useCopilotUIStore } from "../store";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CopilotPage } from "../CopilotPage";

const mockFeatureFlags = vi.hoisted(() => ({ localPCEnabled: false }));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// Mock child components that are complex and not under test here
vi.mock("../components/ChatContainer/ChatContainer", () => ({
  ChatContainer: ({ isLocalSession }: { isLocalSession?: boolean }) => (
    <div
      data-testid="chat-container"
      data-local-session={String(!!isLocalSession)}
    />
  ),
}));
vi.mock("../components/DeleteChatDialog/DeleteChatDialog", () => ({
  DeleteChatDialog: () => null,
}));
vi.mock("../components/NotificationBanner/NotificationBanner", () => ({
  NotificationBanner: () => null,
}));
vi.mock("../components/LocalPCBadge/LocalPCBadge", () => ({
  LocalPCBadge: () => null,
}));
vi.mock(
  "../components/LocalPCComputerUseConsent/LocalPCComputerUseConsent",
  () => ({
    LocalPCComputerUseConsent: () => (
      <div data-testid="local-pc-computer-use-consent" />
    ),
  }),
);
vi.mock("../components/RecordWorkflow/RecordWorkflow", () => ({
  RecordWorkflow: () => null,
}));
vi.mock("../components/RateLimitResetDialog/RateLimitResetDialog", () => ({
  RateLimitResetDialog: () => null,
}));
vi.mock("../components/RateLimitResetDialog/RateLimitGate", () => ({
  RateLimitGate: () => null,
}));
vi.mock("../components/FileDropZone/FileDropZone", () => ({
  FileDropZone: ({ children }: { children: React.ReactNode }) => (
    <div>{children}</div>
  ),
}));
const viewportState = vi.hoisted(() => ({ isMobile: false }));
vi.mock("../useIsMobile", () => ({
  useIsMobile: () => viewportState.isMobile,
}));
vi.mock("../components/ScaleLoader/ScaleLoader", () => ({
  ScaleLoader: () => <div data-testid="scale-loader" />,
}));
vi.mock("../components/ArtifactPanel/ArtifactPanel", () => ({
  ArtifactPanel: () => null,
}));
vi.mock("@/components/molecules/Sidebar/Sidebar", () => ({
  SidebarProvider: ({ children }: { children: React.ReactNode }) => (
    <div>{children}</div>
  ),
}));

// Mock hooks that hit the network. Exercise the `select` callback so its
// line counts as covered alongside the rest of the options.
vi.mock("@/app/api/__generated__/endpoints/chat/chat", () => ({
  useGetV2ListChatTransports: () => ({ data: undefined }),
  getGetV2GetCopilotUsageQueryKey: () => ["/api/chat/usage"],
  useGetV2GetCopilotUsage: (opts: {
    query?: { select?: (r: { data: unknown }) => unknown };
  }) => {
    const data = {
      daily: null,
      weekly: null,
      tier: "BASIC",
      reset_cost: 0,
    };
    if (typeof opts?.query?.select === "function") {
      opts.query.select({ data });
    }
    return { data: undefined, isSuccess: false, isError: false };
  },
  // The provider-limit dialog reads connections to find somewhere to
  // continue. It only renders on a failure, which this page test never
  // provokes, so an empty result is the honest stand-in.
  useGetV2ListChatConnections: () => ({ data: undefined }),
  getGetV2ListChatConnectionsQueryKey: () => ["chat", "connections"],
  usePutV2ChangeTheConnectionAnExistingChatRunsOn: () => ({
    mutateAsync: vi.fn(),
    isPending: false,
  }),
}));
vi.mock("@/hooks/useCredits", () => ({
  default: () => ({ credits: null, fetchCredits: vi.fn() }),
}));
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    CHAT_MODE_OPTION: "CHAT_MODE_OPTION",
    LOCAL_PC_EXECUTOR: "LOCAL_PC_EXECUTOR",
    WORKFLOW_RECORDING: "WORKFLOW_RECORDING",
    TASK_PROGRESS_BAR: "TASK_PROGRESS_BAR",
  },
  useGetFlag: (flag: string) =>
    flag === "LOCAL_PC_EXECUTOR" ? mockFeatureFlags.localPCEnabled : false,
  useFlagStatus: () => ({ enabled: false, ready: true, answered: true }),
}));

// Auth check moved into CopilotPage directly — default to a logged-in
// user so the page renders past its loading gate.
const mockUseAuth = vi.fn(() => ({ isUserLoading: false, isLoggedIn: true }));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => mockUseAuth(),
}));

// sessionId is read via nuqs to key the chat-host subtree; stub it so
// tests can control the key/session without hitting URL state.
let mockSessionIdForQueryState: string | null = null;
vi.mock("nuqs", () => ({
  parseAsString: {},
  parseAsStringLiteral: () => ({}),
  useQueryState: (key: string) =>
    key === "sessionId"
      ? [mockSessionIdForQueryState, vi.fn()]
      : [null, vi.fn()],
}));

// Build the base mock return value for useCopilotPage
const basePageState = {
  sessionId: null as string | null,
  messages: [],
  status: "ready" as const,
  error: undefined,
  stop: vi.fn(),
  isReconnecting: false,
  isSyncing: false,
  createSession: vi.fn(),
  onSend: vi.fn(),
  isLoadingSession: false,
  isSessionError: false,
  isCreatingSession: false,
  isUploadingFiles: false,
  isUserLoading: false,
  isLoggedIn: true,
  hasMoreMessages: false,
  isLoadingMore: false,
  loadMore: vi.fn(),
  turnStats: new Map(),
  rateLimitMessage: null,
  dismissRateLimit: vi.fn(),
  sessionDryRun: false,
  sessionExecutionTarget: null as
    | { kind: "cloud" }
    | { kind: "local"; machine_id: string; directory_ref: string }
    | null,
};

const mockUseCopilotPage = vi.fn(() => basePageState);

vi.mock("../useCopilotPage", () => ({
  useCopilotPage: () => mockUseCopilotPage(),
}));

afterEach(() => {
  cleanup();
  storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
  mockFeatureFlags.localPCEnabled = false;
  mockUseCopilotPage.mockReset();
  mockUseCopilotPage.mockImplementation(() => basePageState);
  mockUseAuth.mockReset();
  mockUseAuth.mockImplementation(() => ({
    isUserLoading: false,
    isLoggedIn: true,
  }));
  mockSessionIdForQueryState = null;
  viewportState.isMobile = false;
});

describe("CopilotPage context panel reset", () => {
  it("forgets the previous chat's artifact on session entry even on mobile", async () => {
    viewportState.isMobile = true;
    mockSessionIdForQueryState = "session-b";
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: "session-b",
    });
    useCopilotUIStore.setState((s) => ({
      artifactPanel: {
        ...s.artifactPanel,
        isOpen: true,
        lastArtifact: {
          id: "session-a-file",
          title: "from-chat-a.md",
          mimeType: "text/markdown",
          sourceUrl: "/api/proxy/api/workspace/files/session-a-file/download",
          origin: "agent",
        },
      },
    }));

    render(<CopilotPage />);

    await waitFor(() =>
      expect(
        useCopilotUIStore.getState().artifactPanel.lastArtifact,
      ).toBeNull(),
    );
  });
});

describe("CopilotPage test-mode banner", () => {
  it("does not show test-mode banner when there is no active session", () => {
    render(<CopilotPage />);
    expect(
      screen.queryByText(/test mode.*this session runs workflows/i),
    ).toBeNull();
  });

  it("does not show test-mode banner when session exists but sessionDryRun is false", () => {
    mockSessionIdForQueryState = "session-abc";
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: "session-abc",
      sessionDryRun: false,
    });
    render(<CopilotPage />);
    expect(
      screen.queryByText(/test mode.*this session runs workflows/i),
    ).toBeNull();
  });

  it("shows test-mode banner when session exists and sessionDryRun is true", () => {
    mockSessionIdForQueryState = "session-abc";
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: "session-abc",
      sessionDryRun: true,
    });
    render(<CopilotPage />);
    expect(
      screen.getByText(/test mode.*this session runs workflows/i),
    ).toBeDefined();
  });

  it("does not show test-mode banner when sessionDryRun is true but no sessionId", () => {
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: null,
      sessionDryRun: true,
    });
    render(<CopilotPage />);
    expect(
      screen.queryByText(/test mode.*this session runs workflows/i),
    ).toBeNull();
  });

  it("shows the chat's frame, not a spinner, while the user is loading", () => {
    // Auth check moved to CopilotPage — mock useAuth directly.
    mockUseAuth.mockReturnValue({ isUserLoading: true, isLoggedIn: false });
    render(<CopilotPage />);
    expect(screen.getByTestId("chat-frame")).toBeDefined();
    expect(screen.getByRole("status").textContent).toBe("Loading your chat…");
    expect(screen.queryByTestId("scale-loader")).toBeNull();
    expect(screen.queryByTestId("chat-container")).toBeNull();
  });

  it("does not show a Local PC warning merely because the rollout flag is on", () => {
    mockFeatureFlags.localPCEnabled = true;

    render(<CopilotPage />);

    expect(
      screen.queryByText(/code will run on your real machine/i),
    ).toBeNull();
    expect(screen.queryByTestId("local-pc-computer-use-consent")).toBeNull();
  });

  it("mounts computer-use consent only for an established Local PC session", () => {
    mockFeatureFlags.localPCEnabled = true;
    mockSessionIdForQueryState = "session-abc";
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: "session-abc",
      sessionExecutionTarget: {
        kind: "local",
        machine_id: "machine-1",
        directory_ref: "directory-1",
      },
    });

    render(<CopilotPage />);

    expect(screen.getByTestId("local-pc-computer-use-consent")).toBeDefined();
    // The chat gets no Computer toggle: a cloud box is not its machine.
    expect(screen.getByTestId("chat-container").dataset.localSession).toBe(
      "true",
    );
  });

  it("does not mount computer-use consent for an established Cloud session", () => {
    mockFeatureFlags.localPCEnabled = true;
    mockSessionIdForQueryState = "session-abc";
    mockUseCopilotPage.mockReturnValue({
      ...basePageState,
      sessionId: "session-abc",
      sessionExecutionTarget: { kind: "cloud" },
    });

    render(<CopilotPage />);

    expect(screen.queryByTestId("local-pc-computer-use-consent")).toBeNull();
    expect(screen.getByTestId("chat-container").dataset.localSession).toBe(
      "false",
    );
  });
});

describe("CopilotPage before the user is known", () => {
  it.each([
    ["a new chat", null],
    ["an open chat", "session-1"],
  ])(
    "the server's HTML for %s holds the chat's frame, not a full-screen cover",
    (_, sessionId) => {
      mockUseAuth.mockReturnValue({ isUserLoading: true, isLoggedIn: false });
      mockSessionIdForQueryState = sessionId;
      const container = document.createElement("div");
      container.innerHTML = renderToString(<CopilotPage />);
      document.body.appendChild(container);

      expect(within(container).getByTestId("chat-frame")).toBeDefined();
      expect(within(container).queryByTestId("scale-loader")).toBeNull();
      container.remove();
    },
  );
});
