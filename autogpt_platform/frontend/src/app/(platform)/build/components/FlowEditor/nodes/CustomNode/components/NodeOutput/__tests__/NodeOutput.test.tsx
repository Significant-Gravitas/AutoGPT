import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import {
  act,
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NodeDataViewer } from "../components/NodeDataViewer/NodeDataViewer";
import { NodeDataRenderer } from "../NodeOutput";

const EMAIL = "Quarterly numbers: revenue is down 12%";

type NodeState = ReturnType<typeof useNodeStore.getState>;

function gmailNode(output: Record<string, string[]> = { email: [EMAIL] }) {
  return {
    id: "node-1",
    type: "custom",
    position: { x: 0, y: 0 },
    data: {
      nodeExecutionResults: [
        {
          node_exec_id: "node-exec-1",
          status: "COMPLETED",
          input_data: { query: "from:finance" },
          output_data: output,
        },
      ],
    },
  };
}

function expectHiddenFromReplay(element: HTMLElement) {
  expect(element.closest(".ph-no-capture")).not.toBeNull();
}

beforeEach(() => {
  useNodeStore.setState({
    nodes: [gmailNode()] as unknown as NodeState["nodes"],
    latestNodeInputData: { "node-1": { query: "from:finance" } },
    latestNodeOutputData: { "node-1": { email: [EMAIL] } },
    accumulatedNodeOutputData: { "node-1": { email: [EMAIL] } },
  });
});

afterEach(() => {
  useNodeStore.setState({
    nodes: [],
    latestNodeInputData: {},
    latestNodeOutputData: {},
    accumulatedNodeOutputData: {},
  });
});

describe("NodeDataRenderer - session replay privacy", () => {
  it("keeps a block's output on the canvas out of session replays", () => {
    render(<NodeDataRenderer nodeId="node-1" />);

    expectHiddenFromReplay(screen.getByText(EMAIL, { exact: false }));
  });

  it("keeps a block's full output out of session replays", () => {
    render(<NodeDataRenderer nodeId="node-1" />);

    fireEvent.click(screen.getByRole("button", { name: "View More" }));

    const dialog = screen.getByRole("dialog");
    expectHiddenFromReplay(within(dialog).getByText(EMAIL, { exact: false }));
  });

  it("keeps a pin's data preview out of session replays", () => {
    render(<NodeDataViewer pinName="email" nodeId="node-1" />);

    fireEvent.click(screen.getByRole("button"));

    const dialog = screen.getByRole("dialog");
    expectHiddenFromReplay(within(dialog).getByText(EMAIL, { exact: false }));
  });
});

it("shows each execution's status and updates the counts when an earlier run finishes", async () => {
  const node = gmailNode();
  const [result] = node.data.nodeExecutionResults;
  node.data.nodeExecutionResults = [
    { ...result, node_exec_id: "earlier", status: "RUNNING", output_data: {} },
    { ...result, node_exec_id: "failed", status: "FAILED", output_data: {} },
    result,
  ];
  useNodeStore.setState({ nodes: [node] as unknown as NodeState["nodes"] });

  render(<NodeDataRenderer nodeId="node-1" />);
  expect(
    screen.getByText("3 executions · 1 running · 1 completed · 1 failed"),
  ).not.toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "View More" }));

  const dialog = within(screen.getByRole("dialog"));
  function execution(id: string) {
    return within(dialog.getByRole("group", { name: `Execution ${id}` }));
  }
  expect(execution("earlier").getByText("Running")).not.toBeNull();
  expect(execution("failed").getByText("Failed")).not.toBeNull();
  expect(execution("node-exec-1").getByText("Completed")).not.toBeNull();

  act(() => {
    const store = useNodeStore.getState();
    const [earlier] = store.getNodeExecutionResults("node-1");
    store.applyNodeExecutionEvent("node-1", {
      ...earlier,
      status: "COMPLETED",
    });
  });

  expect(await execution("earlier").findByText("Completed")).not.toBeNull();
  expect(
    await dialog.findByText(
      "3 executions · 0 running · 2 completed · 1 failed",
    ),
  ).not.toBeNull();
});

it("includes every other status in the execution total", () => {
  const node = gmailNode();
  const [result] = node.data.nodeExecutionResults;
  node.data.nodeExecutionResults = [
    result,
    ...["QUEUED", "REVIEW", "TERMINATED"].map((status) => ({
      ...result,
      node_exec_id: status,
      status,
    })),
  ];
  useNodeStore.setState({ nodes: [node] as unknown as NodeState["nodes"] });

  render(<NodeDataRenderer nodeId="node-1" />);
  expect(
    screen.getByText("4 executions · 0 running · 1 completed · 3 other"),
  ).not.toBeNull();
});

it("shows a running execution before the node has produced any output", () => {
  const node = gmailNode({});
  node.data.nodeExecutionResults[0].status = "RUNNING";
  useNodeStore.setState({
    nodes: [node] as unknown as NodeState["nodes"],
    latestNodeOutputData: { "node-1": {} },
  });
  render(<NodeDataRenderer nodeId="node-1" />);
  expect(
    screen.getByText("1 execution · 1 running · 0 completed"),
  ).not.toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "View More" }));
  expect(
    within(screen.getByRole("dialog")).getByText("Running"),
  ).not.toBeNull();
});

it("shows the files a block saved as images", () => {
  const files = [
    ["workspace://file-1#image/webp", "workspace://file-2#image/png"],
  ];
  useNodeStore.setState({ latestNodeOutputData: { "node-1": { files } } });
  useOrgTeamStore.setState({ activeOrgID: "org-1", activeTeamID: null });

  render(<NodeDataRenderer nodeId="node-1" />);

  expect(
    screen
      .getAllByRole("img", { name: "Image" })
      .map((image) => image.getAttribute("src")),
  ).toEqual([
    "/api/workspace/files/file-1/download?organizationId=org-1&teamId=",
    "/api/workspace/files/file-2/download?organizationId=org-1&teamId=",
  ]);
});
