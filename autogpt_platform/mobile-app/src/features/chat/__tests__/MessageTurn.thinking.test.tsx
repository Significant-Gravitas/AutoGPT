import { act, cleanup, fireEvent, render, screen } from "@testing-library/react-native";
import type { UIMessage } from "ai";

import { MessageTurn } from "../components/MessageTurn";
import type { StepPart } from "../steps";
import {
  KIND_THINKING_PHRASES,
  THINKING_PHRASES,
  THINKING_ROTATE_MS,
} from "../thinkingPhrases";
import type { Turn } from "../turns";

jest.mock("react-native-reanimated", () => {
  const { Text, View } = jest.requireActual("react-native");
  const transition = { duration: () => undefined };
  return {
    __esModule: true,
    default: { View, Text },
    FadeIn: transition,
    FadeInDown: transition,
    useReducedMotion: () => false,
  };
});

jest.mock("../components/Markdown", () => {
  const { Text } = jest.requireActual("react-native");
  return { Markdown: ({ text }: { text: string }) => <Text>{text}</Text> };
});

jest.mock("../components/NoticeCard/NoticeCard", () => ({ NoticeCard: () => null }));
jest.mock("../components/OnboardingCard/OnboardingCard", () => ({ OnboardingCard: () => null }));
jest.mock("../components/SetupCard/SetupCard", () => ({ SetupCard: () => null }));
// The live screen loads a native web view that jest has no module for.
jest.mock("../components/DesktopCard/DesktopCard", () => ({ DesktopCard: () => null }));
// Its table block loads gesture-handler, which needs the real reanimated this file mocks.
jest.mock("../components/VisualAnswer/VisualAnswer", () => ({ VisualAnswer: () => null }));
jest.mock("@/components/Icon", () => ({ Icon: () => null }));

const ALL_THINKING_PHRASES = [
  ...THINKING_PHRASES,
  ...Object.values(KIND_THINKING_PHRASES).flatMap((phrases) => phrases ?? []),
];

const THINKING_PATTERN = new RegExp(
  `^(${ALL_THINKING_PHRASES.map((phrase) => phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})$`,
);

function toolPart(id: string, name = "web_search", extra: Partial<StepPart> = {}): StepPart {
  return {
    type: `tool-${name}`,
    toolCallId: id,
    state: "output-available",
    input: {},
    output: {},
    ...extra,
  } as StepPart;
}

function userMessage(text: string): UIMessage {
  return { id: "user-1", role: "user", parts: [{ type: "text", text }] };
}

function assistantMessage(parts: UIMessage["parts"]): UIMessage {
  return { id: "assistant-1", role: "assistant", parts };
}

function renderTurn(turn: Turn, status: "submitted" | "streaming" | "ready") {
  return render(
    <MessageTurn
      turn={turn}
      sessionID="session-1"
      expertID="expert-1"
      isLast
      status={status}
      onSend={() => true}
      onToast={() => undefined}
    />,
  );
}

function findThinkingLines() {
  return screen.queryAllByText(THINKING_PATTERN);
}

beforeEach(() => {
  jest.useFakeTimers();
});

afterEach(async () => {
  await cleanup();
  jest.useRealTimers();
});

it("shows one pulsing thinking line instead of stacked tool rows while working", async () => {
  const turn: Turn = {
    key: "user-1",
    items: [
      { message: userMessage("Show me the top 10 PRs"), replyText: null },
      {
        message: assistantMessage([
          toolPart("t1"),
          toolPart("t2"),
          toolPart("t3"),
          toolPart("t4"),
          toolPart("t5"),
        ]),
        replyText: null,
      },
    ],
  };

  await renderTurn(turn, "streaming");

  expect(screen.queryAllByText("Working on it")).toHaveLength(0);
  const lines = findThinkingLines();
  expect(lines).toHaveLength(1);
  expect(lines[0].props.numberOfLines).toBe(1);
});

it("keeps one line across submitted-to-streaming and rotates to a fresh phrase", async () => {
  const submittedTurn: Turn = {
    key: "user-1",
    items: [{ message: userMessage("Show me the top 10 PRs"), replyText: null }],
  };

  const { rerender } = await renderTurn(submittedTurn, "submitted");

  const first = findThinkingLines()[0].props.children;
  expect(THINKING_PHRASES).toContain(first);

  const streamingTurn: Turn = {
    key: "user-1",
    items: [
      { message: userMessage("Show me the top 10 PRs"), replyText: null },
      {
        message: assistantMessage([
          toolPart("t1", "web_search", { state: "input-available" }),
        ]),
        replyText: null,
      },
    ],
  };

  await rerender(
    <MessageTurn
      turn={streamingTurn}
      sessionID="session-1"
      expertID="expert-1"
      isLast
      status="streaming"
      onSend={() => true}
      onToast={() => undefined}
    />,
  );

  // Same mounted indicator before the next rotation tick: no flicker.
  expect(findThinkingLines()).toHaveLength(1);
  expect(findThinkingLines()[0].props.children).toBe(first);

  await act(async () => {
    jest.advanceTimersByTime(THINKING_ROTATE_MS);
  });

  const second = findThinkingLines()[0].props.children;
  expect(second).not.toBe(first);
  expect(KIND_THINKING_PHRASES.web).toContain(second);
});

it("folds steps into one expandable row and hides the thinking line once text lands", async () => {
  const turn: Turn = {
    key: "user-1",
    items: [
      { message: userMessage("Show me the top 10 PRs"), replyText: null },
      {
        message: assistantMessage([
          toolPart("t1"),
          toolPart("t2"),
          toolPart("t3"),
          { type: "text", text: "Here are the top PRs.", state: "streaming" },
        ]),
        replyText: null,
      },
    ],
  };

  await renderTurn(turn, "streaming");

  expect(findThinkingLines()).toHaveLength(0);
  expect(screen.getByText("Here are the top PRs.")).toBeTruthy();
  const toggle = screen.getByRole("button", { name: "3 steps" });
  expect(toggle).toBeTruthy();

  await fireEvent.press(toggle);
  expect(screen.getAllByText("Working on it")).toHaveLength(3);
});
