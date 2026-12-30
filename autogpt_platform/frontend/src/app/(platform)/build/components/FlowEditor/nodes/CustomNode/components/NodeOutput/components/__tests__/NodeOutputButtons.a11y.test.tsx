import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  cleanup,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import type { NodeExecutionResult } from "@/app/api/__generated__/models/nodeExecutionResult";
import { NodeDataRenderer } from "../../NodeOutput";
import { NodeDataViewer } from "../NodeDataViewer/NodeDataViewer";
import { ViewMoreData } from "../ViewMoreData";

const result = {
  node_exec_id: "exec-1",
  status: "COMPLETED",
  input_data: { query: "hello" },
  output_data: { answer: ["world"] },
} as unknown as NodeExecutionResult;

const initialState = useNodeStore.getState();

beforeEach(() => {
  useNodeStore.setState({
    getNodeExecutionResults: () => [result],
    getLatestNodeExecutionResult: () => result,
    getLatestNodeInputData: () => result.input_data,
    getLatestNodeOutputData: () => result.output_data,
    getAccumulatedNodeOutputData: () => result.output_data,
  });
});

afterEach(() => {
  cleanup();
  useNodeStore.setState(initialState, true);
});

describe("node output buttons", () => {
  it("every icon-only button has an accessible name", () => {
    render(<NodeDataRenderer nodeId="node-1" />);

    expect(screen.getByRole("button", { name: "Copy input" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Copy output" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "View input data" }),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "View output data" }),
    ).toBeDefined();
  });

  it("names the execution ID copy button in the data preview", async () => {
    render(
      <NodeDataViewer pinName="answer" data={["world"]} execId="exec-1" />,
    );

    await userEvent.click(
      screen.getByRole("button", { name: "View output data" }),
    );

    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByRole("button", { name: "Copy execution ID" }),
    ).toBeDefined();
  });

  it("names the execution ID copy button in View More", async () => {
    render(<ViewMoreData nodeId="node-1" />);

    await userEvent.click(screen.getByRole("button", { name: "View More" }));

    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByRole("button", { name: "Copy execution ID" }),
    ).toBeDefined();
    expect(
      within(dialog).getByRole("button", { name: "Copy output" }),
    ).toBeDefined();
  });
});
