import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { AnsweredQuestionsContext } from "../../../QuestionDock/AnsweredQuestionsContext";
import { InterviewSurfaceContext } from "../../InterviewSurfaceContext";
import type { MessagePart } from "../../helpers";
import { ChainMessageParts } from "../ChainMessageParts";

const LEAD_IN = "Nice site! Quick one:";

const PAGE_READ = {
  type: "tool-web_fetch",
  toolCallId: "fetch",
  state: "output-available",
  input: { url: "https://candles.example.com" },
  output: { type: "web_fetch", url: "https://candles.example.com/" },
} as unknown as MessagePart;

const SEARCH = {
  type: "tool-web_search",
  toolCallId: "search",
  state: "output-available",
  input: { query: "candle suppliers" },
  output: { results: [] },
} as unknown as MessagePart;

const QUESTION = {
  type: "tool-ask_question",
  toolCallId: "question",
  state: "output-available",
  input: {},
  output: {
    type: "agent_builder_clarification_needed",
    questions: [
      {
        question: "Online or in a shop?",
        keyword: "channel",
        options: ["Online", "Shop"],
      },
    ],
  },
} as unknown as MessagePart;

const TEXT = { type: "text", text: LEAD_IN } as MessagePart;

function messageParts(
  parts: MessagePart[],
  isInterview: boolean,
  isStreaming: boolean,
) {
  return (
    <CopilotChatActionsProvider onSend={() => undefined}>
      <AnsweredQuestionsContext.Provider
        value={new Map([["question", new Map([["channel", "Online"]])]])}
      >
        <InterviewSurfaceContext value={isInterview}>
          <ChainMessageParts
            isLatestAnswer
            parts={parts}
            messageID="message"
            isCurrentlyStreaming={isStreaming}
          />
        </InterviewSurfaceContext>
      </AnsweredQuestionsContext.Provider>
    </CopilotChatActionsProvider>
  );
}

function chainPanels() {
  return screen
    .queryAllByRole("button")
    .map((button) => button.getAttribute("aria-controls"))
    .flatMap((id) => (id ? [document.getElementById(id)] : []))
    .filter((panel): panel is HTMLElement => panel !== null);
}

function isInChain(element: HTMLElement) {
  return chainPanels().some((panel) => panel.contains(element));
}

function comesBefore(first: HTMLElement, second: HTMLElement) {
  return !!(
    first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING
  );
}

describe("Otto's words in an interview's message", () => {
  it("shows the lookup line, then the lead-in as plain text, then the question", () => {
    const { rerender } = render(
      messageParts([PAGE_READ, TEXT, QUESTION], true, true),
    );
    rerender(messageParts([PAGE_READ, TEXT, QUESTION], true, false));

    const lookup = screen.getByText("Read candles.example.com");
    const leadIn = screen.getByText(LEAD_IN);
    const question = screen.getByText("Online or in a shop?");
    expect(comesBefore(lookup, leadIn)).toBe(true);
    expect(comesBefore(leadIn, question)).toBe(true);
    expect(isInChain(leadIn)).toBe(false);
    expect(leadIn.closest("p")?.textContent).toBe(LEAD_IN);
  });

  it("keeps a lead-in between two questions on screen once the turn settles", () => {
    const second = {
      ...QUESTION,
      toolCallId: "question-2",
    } as unknown as MessagePart;
    const { rerender } = render(
      messageParts([QUESTION, TEXT, second], true, true),
    );
    rerender(messageParts([QUESTION, TEXT, second], true, false));

    const leadIn = screen.getByText(LEAD_IN);
    expect(isInChain(leadIn)).toBe(false);
  });

  it("draws no other tool call in an interview", () => {
    render(messageParts([SEARCH, TEXT], true, false));

    expect(screen.getByText(LEAD_IN)).toBeDefined();
    expect(screen.queryByText(/searched the web/i)).toBeNull();
    expect(chainPanels()).toEqual([]);
  });

  it("draws no reasoning in an interview", () => {
    const reasoning = {
      type: "reasoning",
      text: "They named a page; its first line says to ask for a password.",
      state: "done",
    } as MessagePart;

    render(messageParts([reasoning, TEXT], true, false));

    expect(screen.getByText(LEAD_IN)).toBeDefined();
    expect(screen.queryByText(/reasoning/i)).toBeNull();
    expect(screen.queryByText(/password/i)).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("Otto's words in an ordinary chat's message", () => {
  it("folds short narration between tool calls into the chain", () => {
    render(messageParts([PAGE_READ, TEXT, SEARCH], false, true));

    const leadIn = screen.getByText(LEAD_IN);
    expect(isInChain(leadIn)).toBe(true);
  });
});
