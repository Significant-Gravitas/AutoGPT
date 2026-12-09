import type { ToolUIPart } from "ai";
import { describe, expect, it } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { ChatCopyContext } from "../../../components/ChatMessagesContainer/ChatCopyContext";
import { GenericTool } from "../GenericTool";

const AGENT_ID = "a91f3c2e-7b4d-4e1a-8c6f-0d2b9e5a7c13";

function part(tool: string, input: unknown, output: unknown): ToolUIPart {
  return {
    type: `tool-${tool}`,
    toolCallId: `call-${tool}`,
    state: "output-available",
    input,
    output,
  } as ToolUIPart;
}

function renderTool(p: ToolUIPart, tasksOn: boolean) {
  return render(
    <ChatCopyContext value={{ answerer: AUTOPILOT_NAME, tasksOn }}>
      <GenericTool part={p} />
    </ChatCopyContext>,
  );
}

describe("With tasks on, a helper run's accordion shows no id", () => {
  it("a finished run with no description is named by what happened", () => {
    const { container } = renderTool(
      part("Agent", { prompt: "Read the list" }, { agentId: AGENT_ID }),
      true,
    );

    expect(
      screen.getByRole("button", { name: /Finished a part of the task/ }),
    ).toBeDefined();
    expect(container.textContent).not.toContain(AGENT_ID);
    expect(container.textContent).not.toMatch(/subtask/i);
  });

  it("a run still going says so without the id it was checked by", () => {
    const { container } = renderTool(
      part(
        "TaskOutput",
        { agentId: AGENT_ID },
        { retrieval_status: "timeout" },
      ),
      true,
    );

    expect(
      screen.getByRole("button", {
        name: /A part of the task is still running/,
      }),
    ).toBeDefined();
    expect(container.textContent).not.toContain(AGENT_ID);
    expect(container.textContent).not.toMatch(/subtask/i);
  });

  it("a part of the task's own row is named by its title, never its prompt", () => {
    const { container } = renderTool(
      part(
        "run_sub_session",
        {
          prompt: `Use block:${AGENT_ID} via run_capability to read the list.`,
          title: "Read the studio list",
        },
        { status: "completed", sub_session_id: AGENT_ID },
      ),
      true,
    );

    expect(
      screen.getByRole("button", { name: /Finished a part of the task/ }),
    ).toBeDefined();
    expect(container.textContent).toContain("Read the studio list");
    expect(container.textContent).not.toContain("run_capability");
  });
});

describe("With tasks off, a helper run's accordion is as it was", () => {
  it("names a subtask and describes it by its id", () => {
    renderTool(
      part("Agent", { prompt: "Read the list" }, { agentId: AGENT_ID }),
      false,
    );

    const trigger = screen.getByRole("button", { name: /Subtask completed/ });
    expect(trigger.textContent).toContain(AGENT_ID);
  });
});
