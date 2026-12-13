import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NodeDataViewer } from "../components/NodeDataViewer/NodeDataViewer";
import { NodeDataRenderer } from "../NodeOutput";

const EMAIL = "Quarterly numbers: revenue is down 12%";

type NodeState = ReturnType<typeof useNodeStore.getState>;

function gmailNode() {
  return {
    id: "node-1",
    type: "custom",
    position: { x: 0, y: 0 },
    data: {
      nodeExecutionResults: [
        {
          node_exec_id: "node-exec-1",
          input_data: { query: "from:finance" },
          output_data: { email: [EMAIL] },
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

it("shows the files a block saved as images", () => {
  const files = [
    ["workspace://file-1#image/webp", "workspace://file-2#image/png"],
  ];
  useNodeStore.setState({ latestNodeOutputData: { "node-1": { files } } });

  render(<NodeDataRenderer nodeId="node-1" />);

  expect(
    screen
      .getAllByRole("img", { name: "Image" })
      .map((image) => image.getAttribute("src")),
  ).toEqual([
    "/api/proxy/api/internal/workspace/files/file-1/download",
    "/api/proxy/api/internal/workspace/files/file-2/download",
  ]);
});
