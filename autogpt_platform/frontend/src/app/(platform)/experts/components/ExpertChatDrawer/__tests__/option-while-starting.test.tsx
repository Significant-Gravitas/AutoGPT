import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { OptionsBlockView } from "@/app/(platform)/copilot/components/RenderUI/components/OptionsBlockView";
import { getGetV2ListSessionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, onTestFinished, test, vi } from "vitest";
import { useExpertChatDrawer } from "../useExpertChatDrawer";

vi.mock("@/services/analytics/posthog-capture", () => ({
  capturePostHogEvent: vi.fn(),
}));

// The drawer's own chat, with an option card in it while it has no session.
function StartingChat() {
  const chat = useExpertChatDrawer({
    target: { expertId: null, name: "Otto", role: "", avatarUrl: null },
    isOpen: true,
    threadKey: 0,
    resumeLatest: false,
    seedPrompt: null,
  });
  return (
    <CopilotChatActionsProvider onSend={chat.onActionSend}>
      <button
        type="button"
        onClick={() => void chat.onSend("Draft the memo").catch(() => {})}
      >
        Send a prompt
      </button>
      <OptionsBlockView
        block={{ type: "options", items: [{ title: "Continue" }] }}
        canAct
      />
    </CopilotChatActionsProvider>
  );
}

function notices() {
  return Array.from(
    document.querySelectorAll("[data-sonner-toast][data-type='error']"),
    (notice) => notice.querySelector("[data-title]")?.textContent,
  );
}

test.each([
  {
    failure: "no plan",
    answer: () => HttpResponse.json({ detail: "No plan" }, { status: 402 }),
    notice: "Sending needs an active plan",
    comesBack: true,
  },
  {
    failure: "a lost organization",
    answer: () => HttpResponse.json({ detail: "Not here" }, { status: 403 }),
    notice: "Could not start the chat",
    comesBack: true,
  },
  {
    failure: "a request lost in transit",
    answer: () => HttpResponse.error(),
    notice: "Could not start the chat",
    comesBack: false,
  },
])(
  "an option that fails with $failure shows one notice",
  async ({ answer, notice, comesBack }) => {
    server.use(
      getGetV2ListSessionsMockHandler200({ sessions: [], total: 0 }),
      http.post("*/api/chat/sessions", answer),
    );
    render(
      <>
        <StartingChat />
        <Toaster />
      </>,
    );
    const option = await screen.findByRole<HTMLButtonElement>("button", {
      name: "Continue",
    });

    await userEvent.click(option);
    await screen.findByText(notice);
    await waitFor(() => expect(option.disabled).toBe(!comesBack));

    expect(notices()).toEqual([notice]);
  },
);

test("an option picked while the chat is still starting comes back", async () => {
  let isCreating = false;
  const started = Promise.withResolvers<void>();
  onTestFinished(() => started.resolve());
  server.use(
    getGetV2ListSessionsMockHandler200({ sessions: [], total: 0 }),
    http.post("*/api/chat/sessions", async () => {
      isCreating = true;
      await started.promise;
      return HttpResponse.error();
    }),
  );
  render(
    <>
      <StartingChat />
      <Toaster />
    </>,
  );
  const option = await screen.findByRole<HTMLButtonElement>("button", {
    name: "Continue",
  });
  await userEvent.click(screen.getByRole("button", { name: "Send a prompt" }));
  await waitFor(() => expect(isCreating).toBe(true));

  await userEvent.click(option);

  await screen.findByText("Couldn't send the message");
  expect(option.disabled).toBe(false);
  expect(notices()).toEqual(["Couldn't send the message"]);
});
