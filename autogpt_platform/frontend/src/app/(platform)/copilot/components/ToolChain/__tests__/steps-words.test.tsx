import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatCopyContext } from "../../ChatMessagesContainer/ChatCopyContext";
import type { MessagePart } from "../../ChatMessagesContainer/helpers";
import { ToolChain } from "../ToolChain";

function todoPart(state: string): MessagePart {
  return {
    type: "tool-TodoWrite",
    state,
    toolCallId: "call-todo",
    input: { todos: [{ content: "Find the studios", status: "in_progress" }] },
    output: state === "output-available" ? "Todos updated" : undefined,
  } as MessagePart;
}

function searchPart(): MessagePart {
  return {
    type: "tool-web_search",
    state: "output-available",
    toolCallId: "call-search",
    input: { query: "game studios" },
    output: { results: [] },
  } as MessagePart;
}

function renderChain(
  parts: MessagePart[],
  tasksOn: boolean,
  streaming = false,
) {
  return render(
    <CopilotChatActionsProvider onSend={vi.fn()}>
      <ChatCopyContext value={{ answerer: AUTOPILOT_NAME, tasksOn }}>
        <ToolChain parts={parts} isStreaming={streaming} />
      </ChatCopyContext>
    </CopilotChatActionsProvider>,
  );
}

describe("The to-do list's row calls its items steps while tasks are on", () => {
  it("a settled chain sums it up as updating the steps", () => {
    renderChain([todoPart("output-available"), searchPart()], true);

    expect(
      screen.getByRole("button", {
        name: /^Updated the steps, searched the web$/,
      }),
    ).toBeDefined();
    expect(screen.getAllByText("Updated the steps").length).toBeGreaterThan(0);
    expect(screen.queryByText(/tasks/i)).toBeNull();
  });

  it("a running list says it is updating the steps", () => {
    renderChain([todoPart("input-available")], true, true);

    expect(screen.getAllByText(/^Updating the steps/).length).toBeGreaterThan(
      0,
    );
    expect(screen.queryByText(/tasks/i)).toBeNull();
  });

  it("with tasks off it reads as it always has", () => {
    renderChain([todoPart("output-available"), searchPart()], false);

    expect(
      screen.getByRole("button", { name: /^Updated tasks, searched the web$/ }),
    ).toBeDefined();
    expect(screen.getAllByText("Updated tasks").length).toBeGreaterThan(0);
  });
});

describe("The to-do list's row has no list of its own while tasks are on", () => {
  it("with tasks on, the to-do row shows no list", async () => {
    renderChain([todoPart("output-available"), searchPart()], true);
    await userEvent.click(
      screen.getByRole("button", {
        name: /^Updated the steps, searched the web$/,
      }),
    );

    expect(screen.getAllByText("Updated the steps").length).toBeGreaterThan(0);
    // The row says what happened and opens nothing: the task card is the
    // one place its steps show.
    expect(
      screen.queryByRole("button", { name: /^Updated the steps$/ }),
    ).toBeNull();
    expect(screen.queryByText("Find the studios")).toBeNull();
    expect(screen.queryByText("Todos updated")).toBeNull();
  });

  it("with tasks off the list shows, as it always has", async () => {
    renderChain([todoPart("output-available"), searchPart()], false);
    await userEvent.click(
      screen.getByRole("button", { name: /^Updated tasks, searched the web$/ }),
    );
    await userEvent.click(
      screen.getByRole("button", { name: /^Updated tasks$/ }),
    );

    expect(screen.getByText("Find the studios")).toBeDefined();
  });
});
