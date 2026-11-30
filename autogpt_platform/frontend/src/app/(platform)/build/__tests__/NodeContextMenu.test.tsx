import { describe, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";
import { render } from "@/tests/integrations/test-utils";
import { NodeContextMenu } from "../components/FlowEditor/nodes/CustomNode/components/NodeContextMenu";

vi.mock("@xyflow/react", () => ({
  useReactFlow: () => ({
    deleteElements: vi.fn(),
  }),
}));

describe("NodeContextMenu", () => {
  it("exposes an accessible name on the node actions menu trigger", () => {
    render(<NodeContextMenu nodeId="node-1" />);
    expect(screen.getByRole("button", { name: "Node actions" })).toBeDefined();
  });
});
