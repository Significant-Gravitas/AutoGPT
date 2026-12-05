import { server } from "@/mocks/mock-server";
import { cleanup, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
  chatTasks,
  taskView,
  userRow,
} from "./fixtures";

const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) =>
  (await import("./chatMocks")).flagMock(importOriginal as never),
);
vi.mock(
  "use-stick-to-bottom",
  async () => (await import("./chatMocks")).stickToBottomMock,
);
vi.mock(
  "@/components/organisms/Conversation/Conversation",
  async () => (await import("./chatMocks")).conversationMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/ChainMessageParts",
  async () => (await import("./chatMocks")).chainMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/AssistantMessageActions",
  async () => (await import("./chatMocks")).actionsMock,
);
vi.mock(
  "framer-motion",
  async () =>
    (await import("../../ExpertTaskCard/__tests__/framerMotionMock"))
      .framerMotionMock,
);

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I got stuck sending the last one."),
];
const STUCK = taskView({
  status: "STUCK",
  live_status: "STUCK",
  waiting_on: "9 sent, 1 failed.",
});

/** Answers the chat's continue route with `status`, recording each ask.
 *  Once asked, the list shows the task working, as the server does while
 *  its chat runs a turn. */
function serveContinue(status: number, body: object) {
  const asked: string[] = [];
  serveChat({
    tasks: () =>
      chatTasks([asked.length ? { ...STUCK, live_status: "WORKING" } : STUCK]),
  });
  server.use(
    http.post("/api/proxy/api/chat/sessions/:id/continue", ({ params }) => {
      asked.push(String(params.id));
      return HttpResponse.json(body, { status });
    }),
  );
  return asked;
}

/** The button goes with the stuck state; focus goes to the card. */
async function cardTakesFocus() {
  await waitFor(() => expect(document.activeElement?.id).toBe("task-task-1"));
}

async function tryAgain() {
  await userEvent.click(
    await screen.findByRole("button", { name: "Ask Max to try again" }),
  );
}

beforeEach(() => {
  flags.tasks = true;
  toast.mockReset();
  chatActions.onSend.mockReset();
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

describe("trying a stuck step again from the chat", () => {
  test("picks the task back up the way Home does, with no message as the person", async () => {
    const asked = serveContinue(202, { turn_id: "turn-1" });
    renderChat(ROWS);

    await tryAgain();

    await waitFor(() => expect(asked).toEqual([SESSION]));
    await waitFor(() =>
      expect(chatActions.onBackendTurn).toHaveBeenCalledTimes(1),
    );
    expect(chatActions.onSend).not.toHaveBeenCalled();
    expect(toast).not.toHaveBeenCalled();
    await cardTakesFocus();
  });

  test("a chat already working counts as on its way", async () => {
    serveContinue(409, { detail: "turn_in_progress" });
    renderChat(ROWS);

    await tryAgain();

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({
        title: "Max is already working on it.",
      }),
    );
    expect(chatActions.onBackendTurn).toHaveBeenCalledTimes(1);
    await cardTakesFocus();
  });

  test("a usage limit says so and starts nothing", async () => {
    serveContinue(429, { detail: "Usage limit reached" });
    renderChat(ROWS);

    await tryAgain();

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({
        title: "Couldn't start again",
        description: "You've reached a usage limit, so this can't start yet.",
        variant: "destructive",
      }),
    );
    expect(chatActions.onBackendTurn).not.toHaveBeenCalled();
    expect(chatActions.onSend).not.toHaveBeenCalled();
  });
});
