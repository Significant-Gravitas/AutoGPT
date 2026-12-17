import { http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatCopyContext } from "../../ChatMessagesContainer/ChatCopyContext";
import type { MessagePart } from "../../ChatMessagesContainer/helpers";
import { SubSessionCard } from "../AgentCards";
import { ToolChain } from "../ToolChain";

// A hand-written prompt that names how the platform runs the work.
const ID = "f8d2f28d-1c6e-4b8a-9d3e-2a7b5c4d6e8f";
const PROMPT = `Use block:${ID} via run_capability to find the right person at each studio.`;
const INPUT = { prompt: PROMPT, title: "Find the right person" };

function subWork(state: string, output?: unknown): MessagePart {
  return {
    type: "tool-run_sub_session",
    state,
    toolCallId: "call-sub",
    input: INPUT,
    output,
  } as MessagePart;
}

function renderChain(part: MessagePart, tasksOn: boolean, streaming: boolean) {
  return render(
    <CopilotChatActionsProvider onSend={vi.fn()}>
      <ChatCopyContext value={{ answerer: AUTOPILOT_NAME, tasksOn }}>
        <ToolChain parts={[part]} isStreaming={streaming} />
      </ChatCopyContext>
    </CopilotChatActionsProvider>,
  );
}

function expectNoPromptOrToolWords(container: HTMLElement) {
  const text = container.textContent ?? "";
  expect(text).not.toContain("block:");
  expect(text).not.toContain(ID.slice(0, 8));
  expect(text).not.toContain("run_capability");
  expect(text).not.toMatch(/\b(subtasks?|sub-sessions?|blocks?)\b/i);
}

describe("With tasks on, a part of the task's row is named by its title", () => {
  it("while it runs, the row and its card show the title and none of the prompt", async () => {
    const { container } = renderChain(subWork("input-available"), true, true);

    expect(
      (
        await screen.findAllByText(
          'Starting a part of the task: "Find the right person"…',
        )
      ).length,
    ).toBeGreaterThan(0);
    expect(await screen.findByText("Find the right person")).toBeDefined();
    // The card under the row names the work, not an Expert it is not.
    expect(screen.getByText("A part of the task")).toBeDefined();
    expect(screen.queryByText("Expert")).toBeNull();
    expectNoPromptOrToolWords(container);
  });

  it("once done, the row says it finished, by its title", () => {
    const { container } = renderChain(
      subWork("output-available", {
        status: "completed",
        response: "Found the people to write to.",
      }),
      true,
      false,
    );

    expect(
      screen.getAllByText(
        'Finished a part of the task: "Find the right person"',
      ).length,
    ).toBeGreaterThan(0);
    expectNoPromptOrToolWords(container);
  });

  it("once done, its card is a part of the task, not an Expert", async () => {
    renderChain(
      subWork("output-available", {
        status: "completed",
        response: "Found the people to write to.",
      }),
      true,
      false,
    );

    expect(await screen.findByText("A part of the task")).toBeDefined();
    expect(screen.queryByText("Expert")).toBeNull();
  });
});

describe("With tasks off, a part of the task's row is as it was", () => {
  it("names its card Expert, as on dev", async () => {
    renderChain(subWork("input-available"), false, true);

    expect(await screen.findByText("Expert")).toBeDefined();
    expect(screen.queryByText("A part of the task")).toBeNull();
  });

  it("names it a subtask and quotes its prompt, as on dev", async () => {
    renderChain(subWork("input-available"), false, true);

    expect(
      (
        await screen.findAllByText(
          `Delegating subtask: "Use block:${ID.slice(0, 35)}…"…`,
        )
      ).length,
    ).toBeGreaterThan(0);
    expect(await screen.findByText(PROMPT)).toBeDefined();
  });
});

describe("A part of the task running in the background", () => {
  function renderCard(tasksOn: boolean) {
    server.use(
      http.get("/api/proxy/api/chat/sessions/:sessionId", () =>
        HttpResponse.json({
          id: "sub-1",
          chat_status: "running",
          active_stream: null,
          background_outcome: null,
          messages: [],
        }),
      ),
    );
    return render(
      <ChatCopyContext value={{ answerer: AUTOPILOT_NAME, tasksOn }}>
        <SubSessionCard
          minimal
          output={{
            status: "running",
            sub_session_id: "sub-1",
            background_task_id: "bg-1",
            sub_autopilot_session_link: "/copilot?sessionId=sub-1",
          }}
        />
      </ChatCopyContext>,
    );
  }

  it("with tasks on, is a part of the task, stopped and opened in those words", async () => {
    const { container } = renderCard(true);

    expect(await screen.findByText("A part of the task")).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Stop this part of the task" }),
    ).toBeDefined();
    expect(screen.getByLabelText("Open its chat")).toBeDefined();
    expect(container.innerHTML).not.toMatch(/subtask|sub-session/i);
  });

  it("with tasks off, is a background subtask as on dev", async () => {
    renderCard(false);

    expect(await screen.findByText("Background subtask")).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Stop background subtask" }),
    ).toBeDefined();
    expect(screen.getByLabelText("Open sub-session")).toBeDefined();
  });
});
