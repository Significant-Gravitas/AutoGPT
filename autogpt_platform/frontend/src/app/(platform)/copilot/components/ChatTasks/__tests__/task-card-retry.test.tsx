import { server } from "@/mocks/mock-server";
import { cleanup, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useCopilotUIStore } from "../../../store";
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

const continueBodies: unknown[] = [];

/** Answers the chat's continue route with `status`, recording each ask (and
 *  its body, in `continueBodies`); `hold` keeps the answer back until released. Once asked, the
 *  list shows the task working, as the server does while its chat runs a
 *  turn. */
function serveContinue(
  status: number,
  body: object,
  hold: Promise<void> = Promise.resolve(),
) {
  const asked: string[] = [];
  continueBodies.length = 0;
  serveChat({
    tasks: () =>
      chatTasks([asked.length ? { ...STUCK, live_status: "WORKING" } : STUCK]),
  });
  server.use(
    http.post(
      "/api/proxy/api/chat/sessions/:id/continue",
      async ({ params, request }) => {
        asked.push(String(params.id));
        continueBodies.push(await request.json().catch(() => null));
        await hold;
        return HttpResponse.json(body, { status });
      },
    ),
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
  useCopilotUIStore.setState({ copilotLlmModel: "standard" });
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

  test("runs on the model the person picked, as a message sent now would", async () => {
    useCopilotUIStore.setState({ copilotLlmModel: "advanced" });
    serveContinue(202, { turn_id: "turn-1" });
    renderChat(ROWS);

    await tryAgain();

    await waitFor(() =>
      expect(continueBodies).toEqual([
        { reason: "try_again", model: "advanced" },
      ]),
    );
  });

  test("is busy while it asks, and a second press asks nothing", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    const asked = serveContinue(202, { turn_id: "turn-1" }, held);
    renderChat(ROWS);

    await tryAgain();
    const button = screen.getByRole("button", { name: "Ask Max to try again" });
    await waitFor(() => expect(button.getAttribute("aria-busy")).toBe("true"));
    await userEvent.click(button);
    release();

    await waitFor(() =>
      expect(chatActions.onBackendTurn).toHaveBeenCalledTimes(1),
    );
    expect(asked).toEqual([SESSION]);
  });

  test("a side panel that can't follow the turn offers no retry", async () => {
    serveContinue(202, { turn_id: "turn-1" });
    renderChat(ROWS, {}, { sidePanel: true });

    expect(await screen.findByText("9 sent, 1 failed.")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Ask Max to try again" }),
    ).toBeNull();
  });

  test("too many chats running says so, in the server's words", async () => {
    const cap =
      "You have 5 tasks already running. Please wait for one of them to finish before starting a new one.";
    serveContinue(429, { detail: cap });
    renderChat(ROWS);

    await tryAgain();

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({
        title: "Couldn't start again",
        description: cap,
        variant: "destructive",
      }),
    );
    expect(chatActions.onBackendTurn).not.toHaveBeenCalled();
  });

  test("a usage limit says so and starts nothing", async () => {
    serveContinue(429, {
      detail: {
        kind: "usage_limit",
        message: "Usage limit reached",
        authProvider: "platform",
        retryable: false,
      },
    });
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
