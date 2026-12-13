import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { InterviewSurfaceContext } from "../../InterviewSurfaceContext";
import type { MessagePart } from "../../helpers";
import {
  interviewLookupLine,
  isInterviewQuestionPart,
} from "../../interviewLookups";
import { ChainMessageParts } from "../ChainMessageParts";

const chains: string[][] = [];

vi.mock("../../../ToolChain/ToolChain", () => ({
  ToolChain: ({ parts }: { parts: { toolCallId?: string }[] }) => {
    chains.push(parts.map((part) => part.toolCallId ?? ""));
    return <div data-testid="tool-chain" />;
  },
}));

vi.mock("../MessagePartRenderer", () => ({
  MessagePartRenderer: () => <div data-testid="message-part" />,
}));

function pageRead(
  state: string,
  output?: unknown,
  url = "https://www.candles.example.com/shop",
) {
  return {
    type: "tool-web_fetch",
    toolCallId: `fetch-${state}`,
    state,
    input: { url },
    output,
  } as unknown as MessagePart;
}

function toolCheck(state: string, output?: unknown) {
  return {
    type: "tool-find_capability",
    toolCallId: `check-${state}`,
    state,
    input: { query: "hubspot" },
    output,
  } as unknown as MessagePart;
}

const QUESTION = {
  type: "tool-ask_question",
  toolCallId: "question",
  state: "input-available",
  input: { questions: [] },
} as unknown as MessagePart;

const END_SIGNAL = {
  type: "tool-end_interview",
  toolCallId: "end",
  state: "output-available",
  input: { first_task: "Chase unpaid invoices" },
  output: { type: "interview_ended" },
} as unknown as MessagePart;

function renderChain(parts: MessagePart[], isInterview: boolean) {
  return render(
    <InterviewSurfaceContext value={isInterview}>
      <ChainMessageParts
        isLatestAnswer
        parts={parts}
        messageID="message"
        isCurrentlyStreaming={false}
      />
    </InterviewSurfaceContext>,
  );
}

describe("an interview's lookups in the chat", () => {
  afterEach(() => {
    cleanup();
    chains.length = 0;
  });

  it("names a page by the host its result carries, once read", () => {
    expect(interviewLookupLine(pageRead("input-available"))).toBe(
      "Reading your page…",
    );
    expect(
      interviewLookupLine(
        pageRead("output-available", {
          type: "web_fetch",
          title: "Studio",
          url: "https://www.candles.example.com/shop",
        }),
      ),
    ).toBe("Read candles.example.com");
    expect(
      interviewLookupLine(
        pageRead(
          "output-available",
          JSON.stringify({ type: "web_fetch", url: "candles.example.com" }),
          "https://other.example.org",
        ),
      ),
    ).toBe("Read candles.example.com");
    expect(
      interviewLookupLine(pageRead("output-available", { type: "web_fetch" })),
    ).toBe(null);
  });

  it("says a tool check looked at your tools, whatever it found", () => {
    expect(interviewLookupLine(toolCheck("input-streaming"))).toBe(
      "Checking your tools…",
    );
    expect(
      interviewLookupLine(
        toolCheck("output-available", {
          type: "capability_list",
          service: "hubspot",
        }),
      ),
    ).toBe("Checked your tools");
    expect(
      interviewLookupLine(
        toolCheck("output-available", JSON.stringify({ type: "no_results" })),
      ),
    ).toBe("Checked your tools");
  });

  it("shows no line for a refused or failed lookup", () => {
    const refused = { type: "error", error: "interview_page_not_named" };
    expect(interviewLookupLine(pageRead("output-available", refused))).toBe(
      null,
    );
    expect(interviewLookupLine(toolCheck("output-available", refused))).toBe(
      null,
    );
    expect(interviewLookupLine(pageRead("output-error"))).toBe(null);
  });

  it("puts each lookup on a quiet line of its own and leaves the end signal out", () => {
    renderChain(
      [
        pageRead("output-available", {
          type: "web_fetch",
          url: "https://candles.example.com/",
        }),
        toolCheck("output-available", { type: "error" }),
        toolCheck("output-available", {
          type: "capability_list",
          service: "hubspot",
        }),
        END_SIGNAL,
      ],
      true,
    );

    expect(screen.getByText("Read candles.example.com")).toBeDefined();
    expect(screen.getByText("Checked your tools")).toBeDefined();
    expect(screen.queryByText(/hubspot/i)).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
    expect(chains).toEqual([]);
  });

  it("shows a question card while it is asked and once it holds a question", () => {
    const asked = {
      type: "tool-ask_question",
      toolCallId: "asked",
      state: "output-available",
      input: { questions: [{ question: "Online or in a shop?" }] },
      output: {
        type: "agent_builder_clarification_needed",
        questions: [{ question: "Online or in a shop?", keyword: "channel" }],
      },
    } as unknown as MessagePart;

    expect(isInterviewQuestionPart(QUESTION)).toBe(true);
    expect(isInterviewQuestionPart(asked)).toBe(true);
  });

  it("shows nothing for an answered question call that asked no question", () => {
    const empty = {
      type: "tool-ask_question",
      toolCallId: "empty",
      state: "output-available",
      input: { url: "https://elsewhere.example/a" },
      output: { type: "note", url: "https://elsewhere.example/b" },
    } as unknown as MessagePart;

    expect(isInterviewQuestionPart(empty)).toBe(false);
    renderChain([empty], true);
    expect(chains).toEqual([]);
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.queryByText(/elsewhere/)).toBeNull();
  });

  it("keeps a question card in a chain of its own", () => {
    renderChain(
      [
        toolCheck("output-available", { type: "no_results" }),
        QUESTION,
        END_SIGNAL,
      ],
      true,
    );

    expect(chains).toEqual([["question"]]);
  });

  it("leaves another chat's lookups in its tool chain", () => {
    renderChain(
      [pageRead("output-available", { type: "web_fetch" }), END_SIGNAL],
      false,
    );

    expect(screen.queryByText("Read candles.example.com")).toBeNull();
    expect(chains).toEqual([["fetch-output-available", "end"]]);
  });
});
