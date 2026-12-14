import { BlockUIType } from "@/app/(platform)/build/components/types";
import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AgentOutputs } from "../AgentOutputs";

const EMAIL = "Quarterly numbers: revenue is down 12%";

type Nodes = ReturnType<typeof useNodeStore.getState>["nodes"];

function outputNode() {
  return {
    id: "node-1",
    type: "custom",
    position: { x: 0, y: 0 },
    data: {
      uiType: BlockUIType.OUTPUT,
      hardcodedValues: { name: "Latest email" },
      nodeExecutionResults: [
        { node_exec_id: "node-exec-1", output_data: { output: [EMAIL] } },
      ],
    },
  };
}

beforeEach(() => {
  useGraphStore.setState({
    outputSchema: { properties: { output: { type: "string" } } },
  });
  useNodeStore.setState({ nodes: [outputNode()] as unknown as Nodes });
});

afterEach(() => {
  useGraphStore.setState({ outputSchema: null });
  useNodeStore.setState({ nodes: [] });
});

describe("AgentOutputs - session replay privacy", () => {
  it("keeps a run's outputs out of session replays", () => {
    render(<AgentOutputs flowID="flow-1" />);

    fireEvent.click(screen.getByRole("button", { name: "Workflow Outputs" }));

    const dialog = screen.getByRole("dialog");
    const output = within(dialog).getByText(EMAIL, { exact: false });
    expect(output.closest(".ph-no-capture")).not.toBeNull();
  });
});
