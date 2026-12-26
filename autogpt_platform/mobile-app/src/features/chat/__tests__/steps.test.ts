import type { UIMessage } from "ai";

import { groupParts, splitLiveTail, stepKind, stepLabel, type StepPart } from "../steps";

type Parts = UIMessage["parts"];

function tool(
  id: string,
  name = "web_search",
  extra: Partial<StepPart> = {},
): StepPart {
  return {
    type: `tool-${name}`,
    toolCallId: id,
    state: "output-available",
    input: {},
    output: {},
    ...extra,
  } as StepPart;
}

describe("stepKind", () => {
  it.each([
    ["TodoWrite", "hidden"],
    ["read_workspace_file", "file"],
    ["web_search", "web"],
    ["schedule_routine", "routine"],
    ["memory_search", "memory"],
    ["add_understanding", "memory"],
    ["read_understanding", "memory"],
    ["bash_exec", "computer"],
    ["connect_integration", "connect"],
    ["list_team", "team"],
    ["ask_question", "message"],
    ["find_library_agent", "workflow"],
    ["something_else", "other"],
  ])("maps %s to %s", (name, kind) => {
    expect(stepKind(name)).toBe(kind);
  });
});

describe("stepLabel", () => {
  it("falls back when there is no title", () => {
    expect(stepLabel(tool("a"))).toBe("Working on it");
  });

  it("adds a suffix to a failed step", () => {
    const part = tool("a", "web_search", {
      title: "Searched the web",
      state: "output-error",
      errorText: "boom",
    } as Partial<StepPart>);
    expect(stepLabel(part)).toBe("Searched the web · didn't finish");
  });
});

describe("groupParts", () => {
  it("joins tools across step-start parts into one block", () => {
    const parts = [
      tool("a"),
      { type: "step-start" },
      tool("b"),
      { type: "text", text: "Done", state: "done" },
    ] as Parts;

    const blocks = groupParts(parts);

    expect(blocks.map((block) => block.kind)).toEqual(["steps", "text"]);
    expect(blocks[0].kind === "steps" && blocks[0].steps).toHaveLength(2);
    expect(blocks[0].key).toBe("a");
  });

  it("drops a run made only of hidden tools", () => {
    expect(groupParts([tool("a", "TodoWrite")] as Parts)).toEqual([]);
  });

  it("splits tools on either side of text into two blocks", () => {
    const parts = [
      tool("a"),
      { type: "text", text: "Halfway", state: "done" },
      tool("b"),
    ] as Parts;

    expect(groupParts(parts).map((block) => block.kind)).toEqual([
      "steps",
      "text",
      "steps",
    ]);
  });

  it("gives the onboarding card a block of its own", () => {
    const parts = [tool("a"), tool("b", "expert_onboarding"), tool("c")] as Parts;

    const blocks = groupParts(parts);

    expect(blocks.map((block) => block.kind)).toEqual([
      "steps",
      "onboarding",
      "steps",
    ]);
    expect(blocks[1].key).toBe("b");
  });

  it("turns a result asking for a service into a setup card", () => {
    const setupOutput = {
      type: "setup_requirements",
      message: "To continue, please connect your GitHub account.",
      setup_info: {
        agent_id: "connect_github",
        agent_name: "GitHub",
        user_readiness: {
          missing_credentials: {
            github_credentials: { provider: "github", types: ["oauth2"] },
          },
        },
      },
    };
    const parts = [
      tool("a"),
      tool("b", "connect_integration", { output: setupOutput } as Partial<StepPart>),
      tool("c"),
    ] as Parts;

    const blocks = groupParts(parts);

    expect(blocks.map((block) => block.kind)).toEqual(["steps", "setup", "steps"]);
    expect(blocks[1].key).toBe("b");
  });

  it("gives start_desktop's live screen a card of its own", () => {
    const link = "/api/proxy/api/desktop-preview?token=abc";
    const output = {
      type: "desktop_stream",
      desktop_stream: { kind: "desktop_stream", url: link, sandbox_id: "box" },
    };
    const parts = [
      tool("a"),
      tool("b", "start_desktop", { output } as Partial<StepPart>),
      tool("c", "start_desktop", { state: "input-available" } as Partial<StepPart>),
    ] as Parts;

    const blocks = groupParts(parts);

    expect(blocks.map((block) => block.kind)).toEqual(["steps", "desktop", "steps"]);
    expect(blocks[1]).toEqual({ kind: "desktop", key: "b", link });
  });

  it("keeps a setup result with nothing missing, or still running, as a step", () => {
    const connected = {
      type: "setup_requirements",
      setup_info: { user_readiness: { missing_credentials: {} } },
    };
    const parts = [
      tool("a", "run_mcp_tool", { output: connected } as Partial<StepPart>),
      tool("b", "connect_integration", { state: "input-available" } as Partial<StepPart>),
    ] as Parts;

    const blocks = groupParts(parts);

    expect(blocks.map((block) => block.kind)).toEqual(["steps"]);
    expect(blocks[0].kind === "steps" && blocks[0].steps).toHaveLength(2);
  });
});

describe("splitLiveTail", () => {
  it("keeps empty live blocks in the thinking state", () => {
    expect(splitLiveTail([], true)).toEqual({
      visibleBlocks: [],
      isThinking: true,
      activeKind: null,
    });
  });

  it("collapses trailing steps and reasoning into one live thinking state", () => {
    const parts = [
      tool("a", "web_search"),
      tool("b", "web_search"),
      { type: "reasoning", text: "sorting", state: "streaming" },
    ] as Parts;

    expect(splitLiveTail(groupParts(parts), true)).toEqual({
      visibleBlocks: [],
      isThinking: true,
      activeKind: null,
    });
  });

  it("reports the kind of the latest running step in the live tail", () => {
    const parts = [
      tool("a", "read_workspace_file"),
      tool("b", "web_search", { state: "input-available" }),
    ] as Parts;

    const tail = splitLiveTail(groupParts(parts), true);

    expect(tail.visibleBlocks).toEqual([]);
    expect(tail.isThinking).toBe(true);
    expect(tail.activeKind).toBe("web");
  });

  it("keeps settled text visible and collapses only the trailing work after it", () => {
    const parts = [
      { type: "text", text: "Let me check that.", state: "done" },
      tool("a", "bash_exec", { state: "input-available" }),
    ] as Parts;

    const tail = splitLiveTail(groupParts(parts), true);

    expect(tail.visibleBlocks.map((block) => block.kind)).toEqual(["text"]);
    expect(tail.isThinking).toBe(true);
    expect(tail.activeKind).toBe("computer");
  });

  it("stops thinking once reply text lands after steps", () => {
    const parts = [
      tool("a", "web_search"),
      tool("b", "web_search"),
      { type: "text", text: "Here are the top 10 PRs.", state: "streaming" },
    ] as Parts;

    const tail = splitLiveTail(groupParts(parts), true);

    expect(tail.visibleBlocks.map((block) => block.kind)).toEqual(["steps", "text"]);
    expect(tail.isThinking).toBe(false);
    expect(tail.activeKind).toBeNull();
  });

  it("shows completed steps and drops stray thinking blocks when not live", () => {
    const parts = [
      tool("a", "web_search"),
      { type: "reasoning", text: "still open", state: "streaming" },
    ] as Parts;

    const tail = splitLiveTail(groupParts(parts), false);

    expect(tail.visibleBlocks.map((block) => block.kind)).toEqual(["steps"]);
    expect(tail.isThinking).toBe(false);
    expect(tail.activeKind).toBeNull();
  });
});

describe("groupParts with a visual answer", () => {
  const cards = {
    type: "ui_blocks",
    blocks: [{ type: "stats", items: [{ label: "Runs", value: "12" }] }],
  };

  it("gives the cards a block of their own between steps", () => {
    const blocks = groupParts([
      tool("a"),
      tool("ui", "render_ui", { output: cards } as Partial<StepPart>),
      tool("b"),
    ] as Parts);
    expect(blocks.map((block) => block.kind)).toEqual(["steps", "visual", "steps"]);
  });

  it("shows a call still running as a step", () => {
    const blocks = groupParts([
      tool("ui", "render_ui", { state: "input-available", output: undefined } as Partial<StepPart>),
    ] as Parts);
    expect(blocks).toEqual([
      { kind: "steps", key: "ui", steps: [expect.objectContaining({ id: "ui", state: "running" })] },
    ]);
  });

  it("leaves no trace of a call that showed nothing", () => {
    const refused = tool("ui", "render_ui", {
      output: { type: "error", message: "Invalid blocks." },
    } as Partial<StepPart>);
    const cut = tool("cut", "render_ui", {
      state: "output-error",
      errorText: "Stopped before it finished",
    } as Partial<StepPart>);
    expect(groupParts([refused, cut] as Parts)).toEqual([]);
  });
});
