import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "@/app/(platform)/copilot/components/CopilotPendingReviews/CopilotPendingReviews";
import {
  getGetV2ListSessionsMockHandler200,
  getPostV2CreateSessionMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV2GetPendingReviewsForChatSessionMockHandler,
  getPostV2ProcessReviewActionMockHandler200,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { expect, onTestFinished, test } from "vitest";
import { useExpertChatDrawer } from "../useExpertChatDrawer";

const REVIEW: PendingHumanReviewModel = {
  node_exec_id: "copilot-node-gmail:ab12",
  node_id: "copilot-node-gmail",
  user_id: "user-1",
  session_id: "chat-1",
  graph_exec_id: null,
  graph_id: null,
  graph_version: null,
  payload: { to: "ada@example.com" },
  instructions: "Gmail Send",
  editable: true,
  status: "WAITING",
  created_at: new Date(),
};

// The drawer's own chat, with a review card in it while it has no session.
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
      <button type="button" onClick={() => void chat.onSend("Draft the memo")}>
        Send a prompt
      </button>
      <CopilotPendingReviews
        chatSessionId="chat-1"
        organizationId={null}
        teamId={null}
      />
    </CopilotChatActionsProvider>
  );
}

test("a review approved while its chat is still starting is reported once", async () => {
  let waiting = [REVIEW];
  let isCreating = false;
  let start = () => {};
  const started = new Promise<void>((resolve) => {
    start = resolve;
  });
  onTestFinished(() => start());
  server.use(
    getGetV2ListSessionsMockHandler200({ sessions: [], total: 0 }),
    getPostV2CreateSessionMockHandler200(async () => {
      isCreating = true;
      await started;
      return getPostV2CreateSessionResponseMock200({ id: "chat-2" });
    }),
    getGetV2GetPendingReviewsForChatSessionMockHandler(() => waiting),
    getPostV2ProcessReviewActionMockHandler200(() => {
      waiting = [];
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );
  const user = userEvent.setup();
  render(
    <>
      <StartingChat />
      <Toaster />
    </>,
  );
  const [approve] = await screen.findAllByRole("button", { name: /^Approve/ });
  await user.click(screen.getByRole("button", { name: "Send a prompt" }));
  await waitFor(() => expect(isCreating).toBe(true));

  await user.click(approve);

  expect(
    await screen.findByText(/^Saved review decisions still apply/),
  ).toBeDefined();
  expect(
    Array.from(
      document.querySelectorAll("[data-sonner-toast][data-type='error']"),
      (notice) => notice.querySelector("[data-title]")?.textContent,
    ),
  ).toEqual(["Couldn't send the review follow-up"]);
});
