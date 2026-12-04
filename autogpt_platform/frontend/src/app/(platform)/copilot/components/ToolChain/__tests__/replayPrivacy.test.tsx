import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import { ChainRowView } from "../ChainRowView";
import type { ChainRow } from "../helpers";

const EMAIL = "Quarterly numbers: revenue is down 12%";

function row(overrides: Partial<ChainRow>): ChainRow {
  return {
    key: "row-1",
    category: "other",
    text: "Ran Gmail Read",
    state: "done",
    ...overrides,
  };
}

function gmailOutput() {
  return {
    type: "block_output",
    message: "Block executed",
    block_id: "25310c70-b89b-43ba-b25c-4dfa7e2a481c",
    block_name: "Gmail Read",
    provider: "google",
    success: true,
    outputs: { email: [EMAIL] },
  };
}

function savedOutput() {
  return {
    type: "workspace_file_metadata",
    message: "Read call-1.json",
    file_id: "file-1",
    name: "call-1.json",
    path: "tool-outputs/call-1.json",
    mime_type: "application/json",
    size_bytes: 90000,
    download_url: "/api/internal/workspace/files/file-1/download",
    preview: EMAIL,
  };
}

function expectHiddenFromReplay(text: string) {
  const element = screen.getByText(text, { exact: false });
  expect(element.closest(".ph-no-capture")).not.toBeNull();
}

describe("ChainRowView - session replay privacy", () => {
  it("keeps a Google block's output out of session replays", () => {
    render(
      <ChainRowView
        row={row({
          tool: "run_block",
          input: { block_id: gmailOutput().block_id, input_data: {} },
          output: gmailOutput(),
        })}
        isLast
      />,
    );

    expectHiddenFromReplay(EMAIL);
  });

  it("keeps a truncated block output out of session replays", () => {
    const preview = `<tool-output-truncated total_chars=90000 workspace_path="tool-outputs/call-1.json">\n${EMAIL}\n</tool-output-truncated>`;
    render(
      <ChainRowView
        row={row({
          tool: "run_capability",
          input: { id: "block:gmail", input: {} },
          output: preview,
        })}
        isLast
      />,
    );

    expectHiddenFromReplay(EMAIL);
  });

  it.each([
    ["by its path", { path: "tool-outputs/call-1.json" }, savedOutput()],
    // A large read reaches the row as a truncated preview, without a path.
    [
      "by its file id",
      { file_id: "file-1" },
      `<tool-output-truncated total_chars=90000>\n${EMAIL}`,
    ],
  ])(
    "keeps a workspace file read %s out of session replays",
    (_label, input, output) => {
      render(
        <ChainRowView
          row={row({
            tool: "read_workspace_file",
            text: "Read call-1.json",
            input,
            output,
          })}
          isLast
        />,
      );

      expectHiddenFromReplay(EMAIL);
    },
  );

  it("keeps a workspace file read through run_capability out of session replays", () => {
    render(
      <ChainRowView
        row={row({
          tool: "run_capability",
          text: "Read call-1.json",
          input: {
            id: "tool:read_workspace_file",
            input: { path: "tool-outputs/call-1.json" },
          },
          output: savedOutput(),
        })}
        isLast
      />,
    );

    expectHiddenFromReplay(EMAIL);
  });

  it.each([
    [
      "a saved tool result",
      "read_tool_result",
      {
        file_path:
          "/home/user/.claude/projects/session-1/tool-results/call-1.txt",
      },
      `     1\t${EMAIL}`,
    ],
    [
      "a workspace URI",
      "read_tool_result",
      { file_path: "workspace://file-1" },
      `     1\t${EMAIL}`,
    ],
    [
      "a truncated saved tool result",
      "read_tool_result",
      { file_path: "workspace://file-1" },
      `<tool-output-truncated total_chars=90000>\n${EMAIL}`,
    ],
    [
      "a saved tool result through read_file",
      "read_file",
      {
        file_path:
          "/home/user/.claude/projects/session-1/tool-results/call-1.txt",
      },
      `     1\t${EMAIL}`,
    ],
  ])("keeps %s out of session replays", (_label, tool, input, output) => {
    render(
      <ChainRowView
        row={row({ tool, text: "Read the full result", input, output })}
        isLast
      />,
    );

    expectHiddenFromReplay(EMAIL);
  });

  it.each([
    ["view_agent_output", { agent_name: "Inbox digest" }],
    ["run_agent", { username_agent_slug: "me/inbox-digest" }],
  ])(
    "keeps a workflow run's outputs from %s out of session replays",
    (tool, input) => {
      render(
        <ChainRowView
          row={row({
            tool,
            text: "Inbox digest",
            input,
            output: {
              type: "agent_output",
              message: "Found execution outputs",
              execution: {
                execution_id: "exec-1",
                status: "COMPLETED",
                outputs: { email: [EMAIL] },
              },
            },
          })}
          isLast
        />,
      );

      expectHiddenFromReplay(EMAIL);
    },
  );

  it("leaves other tools' output in session replays", () => {
    render(
      <ChainRowView
        row={row({
          tool: "search_docs",
          text: "Searched docs",
          input: { query: "agents" },
          output: { result: "How to build an agent" },
        })}
        isLast
      />,
    );

    const element = screen.getByText("How to build an agent", { exact: false });
    expect(element.closest(".ph-no-capture")).toBeNull();
  });
});
