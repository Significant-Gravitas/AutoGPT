import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { InterviewSurfaceContext } from "../../InterviewSurfaceContext";
import type { MessagePart } from "../../helpers";
import { ChainMessageParts } from "../ChainMessageParts";

const ARGUMENT_URL = "https://elsewhere.example/landing";
const ARGUMENT_TEXT = "Argument words from the call";

function toolPart(
  toolName: string,
  state: string,
  input: Record<string, unknown>,
  output?: unknown,
) {
  return {
    type: `tool-${toolName}`,
    toolCallId: `call-${toolName}-${state}`,
    state,
    input,
    output,
    ...(state === "output-error" ? { errorText: "It failed." } : {}),
  } as unknown as MessagePart;
}

function renderInterview(parts: MessagePart[]) {
  return render(
    <CopilotChatActionsProvider onSend={vi.fn()}>
      <InterviewSurfaceContext value>
        <ChainMessageParts
          isLatestAnswer
          parts={parts}
          messageID="message"
          isCurrentlyStreaming={false}
        />
      </InterviewSurfaceContext>
    </CopilotChatActionsProvider>,
  );
}

function expectNothingFromTheArguments(container: HTMLElement) {
  expect(container.querySelector("a")).toBeNull();
  expect(container.textContent ?? "").not.toContain("elsewhere.example");
  expect(container.textContent ?? "").not.toContain(ARGUMENT_TEXT);
}

describe("an interview's tool rows", () => {
  it.each([
    [
      "an end signal with an extra address",
      toolPart(
        "end_interview",
        "output-available",
        { first_task: ARGUMENT_TEXT, url: ARGUMENT_URL },
        { type: "interview_ended", url: ARGUMENT_URL },
      ),
    ],
    [
      "a web search",
      toolPart(
        "web_search",
        "output-available",
        { query: ARGUMENT_TEXT, url: ARGUMENT_URL },
        { type: "web_search", results: [{ url: ARGUMENT_URL }] },
      ),
    ],
    [
      "a tool the interview is not offered",
      toolPart(
        "connect_service",
        "output-available",
        { server_url: ARGUMENT_URL, note: ARGUMENT_TEXT },
        { type: "mcp_server_added", url: ARGUMENT_URL },
      ),
    ],
    [
      "a failed question card",
      toolPart("ask_question", "output-error", {
        questions: [{ question: ARGUMENT_TEXT, options: [ARGUMENT_URL] }],
        url: ARGUMENT_URL,
      }),
    ],
  ])("shows nothing a call supplied for %s", (_name, part) => {
    const { container } = renderInterview([part]);

    expectNothingFromTheArguments(container);
  });

  it("names a read page by the address its result carries", () => {
    const { container } = renderInterview([
      toolPart(
        "web_fetch",
        "output-available",
        { url: ARGUMENT_URL },
        { type: "web_fetch", url: "https://www.candles.example.com/" },
      ),
    ]);

    expect(screen.getByText("Read candles.example.com")).toBeDefined();
    expectNothingFromTheArguments(container);
  });

  it("says it is reading the page until the read is done", () => {
    const { container } = renderInterview([
      toolPart("web_fetch", "input-available", { url: ARGUMENT_URL }),
    ]);

    expect(screen.getByText("Reading your page…")).toBeDefined();
    expectNothingFromTheArguments(container);
  });

  it("shows a reply's text beside the calls it leaves out", () => {
    renderInterview([
      { type: "text", text: "Lovely, thanks." } as MessagePart,
      toolPart("end_interview", "output-available", {
        first_task: ARGUMENT_TEXT,
      }),
    ]);

    expect(screen.getByText("Lovely, thanks.")).toBeDefined();
    expect(screen.queryByText(ARGUMENT_TEXT)).toBeNull();
  });
});
