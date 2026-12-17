import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatCopyContext } from "../../ChatMessagesContainer/ChatCopyContext";
import type { MessagePart } from "../../ChatMessagesContainer/helpers";
import {
  SUB_WORK_BACKGROUND,
  SUB_WORK_WAITING,
} from "../../GenericTool/subWorkWords";
import { ToolChain } from "../ToolChain";

// The Claude agent SDK's own helper run, with what its tools hand back: live
// as JSON text, from a saved chat as an object, or as the text the model
// reads when the backend has nothing else.
const ID = "a3f9c1";
const PROMPT =
  "Use block:f8d2f28d-1c6e-4b8a-9d3e-2a7b5c4d6e8f via run_capability to find the right person at each studio.";
const INPUT = {
  description: "Find the right person",
  prompt: PROMPT,
  subagent_type: "general-purpose",
};
const CHECK_INPUT = { task_id: ID, block: true, timeout: 30000 };
const REPORT = "Found the people to write to at all three studios.";

const FINISHED = {
  status: "completed",
  prompt: PROMPT,
  agentId: ID,
  content: [{ type: "text", text: REPORT }],
  totalToolUseCount: 4,
  totalDurationMs: 18234,
  totalTokens: 5120,
  usage: {
    input_tokens: 4000,
    output_tokens: 1120,
    cache_creation_input_tokens: null,
    cache_read_input_tokens: null,
    server_tool_use: { web_search_requests: 0, web_fetch_requests: 0 },
    service_tier: "standard",
    cache_creation: null,
  },
};
const FINISHED_AS_TEXT = `${REPORT}agentId: ${ID} (for resuming to continue this agent's work if needed)
<usage>total_tokens: 5120
tool_uses: 4
duration_ms: 18234</usage>`;
const IN_BACKGROUND = {
  isAsync: true,
  status: "async_launched",
  agentId: ID,
  description: "Find the right person",
  prompt: PROMPT,
  outputFile: `/tmp/claude/tasks/${ID}.output`,
};
// A check on a run reads back the run's transcript, one entry a line.
function transcript(done: boolean) {
  const lines = [
    { type: "user", agentId: ID, message: { role: "user", content: PROMPT } },
    {
      type: "assistant",
      agentId: ID,
      message: {
        role: "assistant",
        content: [
          { type: "text", text: "Checking each studio's site first." },
          {
            type: "tool_use",
            id: "toolu_01",
            name: "mcp__copilot__run_block",
            input: { block_id: "f8d2f28d-1c6e-4b8a-9d3e-2a7b5c4d6e8f" },
          },
        ],
      },
    },
    {
      type: "user",
      agentId: ID,
      message: {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "toolu_01", content: "ok" },
        ],
      },
    },
    ...(done
      ? [
          {
            type: "assistant",
            agentId: ID,
            message: {
              role: "assistant",
              content: [{ type: "text", text: REPORT }],
            },
          },
        ]
      : []),
  ];
  return lines.map((line) => JSON.stringify(line)).join("\n");
}

function checked(retrieval: string, status: string, done: boolean) {
  return {
    retrieval_status: retrieval,
    task: {
      task_id: ID,
      task_type: "local_agent",
      status,
      description: "Find the right person",
      output: transcript(done),
      prompt: PROMPT,
      result: transcript(done),
    },
  };
}

const CAME_BACK = checked("success", "completed", true);
const CAME_BACK_AS_TEXT = `<retrieval_status>success</retrieval_status>

<task_id>${ID}</task_id>

<task_type>local_agent</task_type>

<status>completed</status>

<output>
${transcript(true)}
</output>`;
const NOT_READY = checked("not_ready", "running", false);
const STILL_RUNNING = { retrieval_status: "timeout", task: null };

function part(tool: string, input: unknown, output: unknown): MessagePart {
  return {
    type: `tool-${tool}`,
    state: "output-available",
    toolCallId: `call-${tool}`,
    input,
    output,
  } as MessagePart;
}

function renderChain(p: MessagePart, tasksOn: boolean) {
  return render(
    <CopilotChatActionsProvider onSend={vi.fn()}>
      <ChatCopyContext value={{ answerer: AUTOPILOT_NAME, tasksOn }}>
        <ToolChain parts={[p]} isStreaming={false} />
      </ChatCopyContext>
    </CopilotChatActionsProvider>,
  );
}

async function openRow(name: string) {
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: /delegated work/i }));
  const row = screen.getByRole("button", { name });
  await user.click(row);
  expect(row.getAttribute("aria-expanded")).toBe("true");
}

function expectOnlyCustomerWords(container: HTMLElement) {
  const text = container.textContent ?? "";
  expect(text).not.toContain(ID);
  expect(text).not.toContain("block:");
  expect(text).not.toContain("run_capability");
  expect(text).not.toContain("f8d2f28d");
  expect(text).not.toMatch(/toolu_|run_block|tool_use|Checking each studio/);
  expect(text).not.toMatch(
    /\b(subtasks?|sub-sessions?|blocks?|sandbox(es)?)\b/i,
  );
  expect(text).not.toMatch(/agent ?id|prompt|usage|tokens|output ?file/i);
}

const TASKS_ON: [string, MessagePart, string, string][] = [
  [
    "a finished run, live",
    part("Agent", INPUT, JSON.stringify(FINISHED)),
    "Finished “Find the right person”",
    REPORT,
  ],
  [
    "a finished run, from a saved chat",
    part("Task", INPUT, FINISHED),
    "Finished “Find the right person”",
    REPORT,
  ],
  [
    "a finished run the backend only has as text",
    part("Agent", INPUT, FINISHED_AS_TEXT),
    "Finished “Find the right person”",
    REPORT,
  ],
  [
    "a run started in the background",
    part("Agent", INPUT, JSON.stringify(IN_BACKGROUND)),
    "Started “Find the right person” in the background",
    SUB_WORK_BACKGROUND,
  ],
  [
    "a run checked on that came back",
    part("TaskOutput", CHECK_INPUT, JSON.stringify(CAME_BACK)),
    "A part of the task came back",
    REPORT,
  ],
  [
    "a run checked on that came back, as text",
    part("TaskOutput", CHECK_INPUT, CAME_BACK_AS_TEXT),
    "A part of the task came back",
    REPORT,
  ],
  [
    "a run checked on that is not done yet",
    part("TaskOutput", CHECK_INPUT, JSON.stringify(NOT_READY)),
    "A part of the task is still running…",
    SUB_WORK_WAITING,
  ],
  [
    "a run checked on that is still going",
    part("TaskOutput", CHECK_INPUT, STILL_RUNNING),
    "A part of the task is still running…",
    SUB_WORK_WAITING,
  ],
];

describe("With tasks on, the SDK's own helper run opens to what it came back with", () => {
  it.each(TASKS_ON)("%s", async (_, p, rowName, body) => {
    const { container } = renderChain(p, true);

    await openRow(rowName);

    expect(screen.getByText(body)).toBeDefined();
    expectOnlyCustomerWords(container);
  });
});

describe("With tasks off, the SDK's own helper run opens as it did", () => {
  it("a finished run lists its raw result", async () => {
    renderChain(part("Agent", INPUT, JSON.stringify(FINISHED)), false);

    await openRow("Subtask completed: Find the right person");

    expect(screen.getByText("Prompt")).toBeDefined();
    expect(screen.getByText(PROMPT)).toBeDefined();
    expect(screen.getByText("AgentId")).toBeDefined();
    expect(screen.getByText(ID)).toBeDefined();
    expect(screen.getByText("TotalTokens")).toBeDefined();
  });

  it("a run checked on lists its raw result", async () => {
    renderChain(
      part("TaskOutput", CHECK_INPUT, JSON.stringify(CAME_BACK)),
      false,
    );

    await openRow("Subtask result received");

    expect(screen.getByText("Retrieval status")).toBeDefined();
    expect(screen.getByText("success")).toBeDefined();
    expect(screen.getByText(/"task_id":"a3f9c1"/)).toBeDefined();
  });
});
