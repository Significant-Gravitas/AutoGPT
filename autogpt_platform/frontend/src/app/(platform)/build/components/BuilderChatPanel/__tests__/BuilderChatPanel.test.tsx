import {
  render,
  screen,
  fireEvent,
  cleanup,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { BuilderChatPanel } from "../BuilderChatPanel";

vi.mock("../useBuilderChatPanel", () => ({
  useBuilderChatPanel: vi.fn(),
}));

import { useBuilderChatPanel } from "../useBuilderChatPanel";

const mockUseBuilderChatPanel = vi.mocked(useBuilderChatPanel);

function makeMockHook(
  overrides: Partial<ReturnType<typeof useBuilderChatPanel>> = {},
): ReturnType<typeof useBuilderChatPanel> {
  return {
    isOpen: false,
    handleToggle: vi.fn(),
    panelRef: undefined,
    sessionId: null,
    flowID: null,
    flowVersion: null,
    messages: [],
    status: "ready",
    error: undefined,
    stop: vi.fn(),
    onSend: vi.fn(),
    queuedMessages: [],
    isBootstrapping: false,
    hasNoModel: false,
    chatPlan: { isOff: false, offReason: null, hint: null, isLoading: false },
    revertTargetVersion: null,
    handleRevert: vi.fn(),
    bindError: null,
    bootstrapError: null,
    retryBind: vi.fn(),
    retryBootstrap: vi.fn(),
    transportCheckError: null,
    retryTransportCheck: vi.fn(),
    ...overrides,
  } as ReturnType<typeof useBuilderChatPanel>;
}

const orgTeamState = useOrgTeamStore.getState();

beforeEach(() => {
  mockUseBuilderChatPanel.mockReturnValue(makeMockHook());
});

afterEach(() => {
  cleanup();
  useOrgTeamStore.setState(orgTeamState, true);
});

describe("BuilderChatPanel", () => {
  it("renders the toggle button when closed", () => {
    render(<BuilderChatPanel />);
    expect(screen.getByLabelText("Chat with builder")).toBeDefined();
  });

  it("does not render the panel content when closed", () => {
    render(<BuilderChatPanel />);
    expect(screen.queryByText("Chat with Builder")).toBeNull();
  });

  it("calls handleToggle when the toggle button is clicked", () => {
    const handleToggle = vi.fn();
    mockUseBuilderChatPanel.mockReturnValue(makeMockHook({ handleToggle }));
    render(<BuilderChatPanel />);
    fireEvent.click(screen.getByLabelText("Chat with builder"));
    expect(handleToggle).toHaveBeenCalledOnce();
  });

  it("renders the panel header when open", () => {
    mockUseBuilderChatPanel.mockReturnValue(makeMockHook({ isOpen: true }));
    render(<BuilderChatPanel />);
    expect(screen.getByText("Chat with Builder")).toBeDefined();
    expect(screen.getByRole("complementary")).toBeDefined();
  });

  it("shows bootstrapping state when isBootstrapping is true", () => {
    mockUseBuilderChatPanel.mockReturnValue(
      makeMockHook({ isOpen: true, isBootstrapping: true }),
    );
    render(<BuilderChatPanel />);
    expect(screen.getByText(/Preparing builder chat/i)).toBeDefined();
  });

  it("shows the Revert button when a revert target is available", () => {
    const handleRevert = vi.fn();
    mockUseBuilderChatPanel.mockReturnValue(
      makeMockHook({ isOpen: true, revertTargetVersion: 3, handleRevert }),
    );
    render(<BuilderChatPanel />);
    const revert = screen.getByRole("button", { name: /Revert to version 3/i });
    expect(revert).toBeDefined();
    fireEvent.click(revert);
    expect(handleRevert).toHaveBeenCalledOnce();
  });

  // A link to a workflow opens the builder in the workflow's organization.
  it.each([
    ["a team's workflow", ACME, PERSONAL, "This message wasn't sent."],
    [
      "the person's own workflow",
      PERSONAL,
      ACME,
      "Sending needs an active plan, so this message wasn't sent.",
    ],
  ])(
    "a refused message goes by the plan of the organization of %s, not the open one",
    async (_workflow, own, open, title) => {
      useOrgTeamStore.setState({
        activeOrgID: open.id,
        personalOrgID: PERSONAL.id,
        orgs: [PERSONAL, ACME],
        isLoaded: true,
      });
      mockUseBuilderChatPanel.mockReturnValue(
        makeMockHook({
          isOpen: true,
          sessionId: "builder-chat",
          status: "error",
          error: new ApiError("Payment required", 402, {}),
          tenantScope: { organizationId: own.id, teamId: null, isReady: true },
        }),
      );
      render(<BuilderChatPanel />);

      expect(await screen.findByText(title)).toBeDefined();
    },
  );

  it("does not show the Revert button when revertTargetVersion is null", () => {
    mockUseBuilderChatPanel.mockReturnValue(
      makeMockHook({ isOpen: true, revertTargetVersion: null }),
    );
    render(<BuilderChatPanel />);
    expect(screen.queryByRole("button", { name: /Revert/i })).toBeNull();
  });

  it("shows a Retry button and bind error title when bindError is set", () => {
    const retryBind = vi.fn();
    mockUseBuilderChatPanel.mockReturnValue(
      makeMockHook({
        isOpen: true,
        isBootstrapping: false,
        bindError: "failed_to_bind_builder_session",
        retryBind,
      }),
    );
    render(<BuilderChatPanel />);
    expect(screen.getByText(/Could not start the builder chat/i)).toBeDefined();
    const retry = screen.getByRole("button", { name: /Retry/i });
    fireEvent.click(retry);
    expect(retryBind).toHaveBeenCalledOnce();
    expect(screen.queryByText(/Preparing builder chat/i)).toBeNull();
  });

  it("shows a Retry button and bootstrap error title when bootstrapError is set", () => {
    const retryBootstrap = vi.fn();
    mockUseBuilderChatPanel.mockReturnValue(
      makeMockHook({
        isOpen: true,
        isBootstrapping: false,
        bootstrapError: "failed_to_bootstrap_agent",
        retryBootstrap,
      }),
    );
    render(<BuilderChatPanel />);
    expect(
      screen.getByText(/Could not create a blank workflow/i),
    ).toBeDefined();
    const retry = screen.getByRole("button", { name: /Retry/i });
    fireEvent.click(retry);
    expect(retryBootstrap).toHaveBeenCalledOnce();
  });
});
