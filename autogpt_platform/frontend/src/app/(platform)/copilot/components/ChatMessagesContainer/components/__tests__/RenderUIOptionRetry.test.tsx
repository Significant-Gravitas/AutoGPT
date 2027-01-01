import { TEAM_ORG_PLAN_REQUIRED } from "@/components/contextual/PaywallToast/paywall-detail";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/api-error";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ChatUsageOrganizationContext } from "../../../../ChatUsageOrganizationContext";
import { CopilotAuthError } from "../../../../helpers";
import { QueueFollowUpFullError } from "../../../../helpers/queueFollowUpMessage";
import { ReportedSendError } from "../../../../helpers/reportedSendError";
import { SendInFlightError } from "../../../../stream/turnRuntime";
import output from "../../../RenderUI/__tests__/renderUIOutput.json";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import type { MessagePart } from "../../helpers";
import { ChainMessageParts } from "../ChainMessageParts";

vi.mock("../../../ToolChain/ToolChain", () => ({
  ToolChain: () => <div data-testid="tool-chain" />,
}));

vi.mock("@/services/analytics/posthog-capture", () => ({
  capturePostHogEvent: vi.fn(),
}));

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
}));

afterEach(cleanup);

const optionPart = {
  type: "tool-render_ui",
  toolCallId: "call-1",
  state: "output-available",
  input: {},
  output: {
    ...output,
    blocks: output.blocks.filter((block) => block.type === "options"),
  },
} as unknown as MessagePart;

function renderOptions(
  onSend: (message: string) => Promise<void>,
  hasLaterMessage = false,
) {
  return (
    <>
      <Toaster />
      <CopilotChatActionsProvider onSend={onSend}>
        <ChainMessageParts
          parts={[optionPart]}
          messageID="message-1"
          isCurrentlyStreaming={false}
          canActOnCards={!hasLaterMessage}
          isLatestAnswer={!hasLaterMessage}
        />
        {hasLaterMessage && (
          <ChainMessageParts
            parts={[{ ...optionPart, toolCallId: "call-2" } as MessagePart]}
            messageID="message-2"
            isCurrentlyStreaming={false}
            canActOnCards
            isLatestAnswer
          />
        )}
      </CopilotChatActionsProvider>
    </>
  );
}

it.each([
  new TypeError("Failed to fetch"),
  new Error("Expected 200 from /messages/pending; got 429"),
  new Error("This conversation is temporarily unavailable; try again shortly"),
  undefined,
])(
  "keeps an unconfirmed option from sending again without blocking a later card (%s)",
  async (error) => {
    const firstSend = Promise.withResolvers<void>();
    const onSend = vi
      .fn<(message: string) => Promise<void>>()
      .mockReturnValueOnce(firstSend.promise)
      .mockResolvedValueOnce(undefined);
    const { rerender } = render(renderOptions(onSend));

    const option = screen.getByRole<HTMLButtonElement>("button", {
      name: /^Fix enrichment/,
    });
    fireEvent.click(option);
    expect(option.disabled).toBe(true);
    fireEvent.click(option);
    expect(onSend).toHaveBeenCalledExactlyOnceWith("Fix enrichment");

    await act(async () => {
      firstSend.reject(error);
    });

    expect(
      await screen.findByText("Couldn't confirm the message was sent"),
    ).toBeDefined();
    expect(option.disabled).toBe(true);
    fireEvent.click(option);
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(
      screen.getByText("Check the chat to see whether the message arrived."),
    ).toBeDefined();
    expect(screen.queryByText(/try again/i)).toBeNull();

    rerender(renderOptions(onSend, true));
    const [previousOption, laterOption] =
      screen.getAllByRole<HTMLButtonElement>("button", {
        name: /^Fix enrichment/,
      });
    expect(previousOption.disabled).toBe(true);
    expect(laterOption.disabled).toBe(false);
    await act(async () => {
      fireEvent.click(laterOption);
    });
    expect(onSend).toHaveBeenNthCalledWith(2, "Fix enrichment");
    expect(laterOption.disabled).toBe(true);
  },
);

it("re-enables the option without a second message when the refusal was already shown", async () => {
  const onSend = vi
    .fn<(message: string) => Promise<void>>()
    .mockRejectedValueOnce(new ReportedSendError("Organization is loading"));
  render(renderOptions(onSend));

  const option = screen.getByRole<HTMLButtonElement>("button", {
    name: /^Fix enrichment/,
  });
  await act(async () => {
    fireEvent.click(option);
  });

  expect(option.disabled).toBe(false);
  // Toasts show in the order they are raised, so once this one is there, any
  // the refusal raised is too.
  act(() => {
    toast({ title: "A later notice" });
  });
  await screen.findByText("A later notice");
  const notifications = screen.getByRole("region", { name: /^Notifications/ });
  const shown = within(notifications)
    .getAllByRole("listitem")
    .map((item) => item.textContent);
  expect(shown).toEqual(["A later notice"]);
});

it.each([
  [new CopilotAuthError(), "Couldn't send the message"],
  [new SendInFlightError(), "Couldn't send the message"],
  [new QueueFollowUpFullError(), "Couldn't send the message"],
  [new ApiError("No plan", 402, null), "Sending needs an active plan"],
  [
    new ApiError("You are no longer in this organization", 403, null),
    /You are no longer in this organization/,
  ],
])(
  "lets the user retry after a definite send rejection (%s)",
  async (error, title) => {
    const onSend = vi
      .fn<(message: string) => Promise<void>>()
      .mockRejectedValueOnce(error)
      .mockResolvedValueOnce(undefined);
    render(renderOptions(onSend));

    const option = screen.getByRole<HTMLButtonElement>("button", {
      name: /^Fix enrichment/,
    });
    await act(async () => {
      fireEvent.click(option);
    });
    expect(await screen.findByText(title)).toBeDefined();
    expect(option.disabled).toBe(false);

    await act(async () => {
      fireEvent.click(option);
    });
    expect(onSend).toHaveBeenNthCalledWith(2, "Fix enrichment");
    expect(option.disabled).toBe(true);
    fireEvent.click(option);
    expect(onSend).toHaveBeenCalledTimes(2);
  },
);

it("shows the plan notice of the chat's organization, not of the one open in the app", async () => {
  const orgTeamState = useOrgTeamStore.getState();
  useOrgTeamStore.setState({
    activeOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  const onSend = vi
    .fn<(message: string) => Promise<void>>()
    .mockRejectedValueOnce(new ApiError("No plan", 402, null));

  try {
    render(
      <ChatUsageOrganizationContext value={ACME.id}>
        {renderOptions(onSend)}
      </ChatUsageOrganizationContext>,
    );
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /^Fix enrichment/ }));
    });

    expect(
      await screen.findByText(TEAM_ORG_PLAN_REQUIRED, { exact: false }),
    ).toBeDefined();
    // A personal plan wouldn't help here.
    expect(screen.queryByRole("link", { name: "See plans" })).toBeNull();
  } finally {
    useOrgTeamStore.setState(orgTeamState, true);
  }
});
