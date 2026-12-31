import type { ReactNode } from "react";
import { Position } from "@xyflow/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@/tests/integrations/test-utils";
import CustomEdge from "../CustomEdge";

vi.mock("@xyflow/react", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@xyflow/react")>()),
  BaseEdge: () => null,
  EdgeLabelRenderer: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("../components/JSBeads", () => ({
  JSBeads: () => null,
}));

afterEach(() => {
  cleanup();
});

describe("CustomEdge", () => {
  it("names the remove connection button", () => {
    render(
      <CustomEdge
        id="a-b"
        source="a"
        target="b"
        sourceX={0}
        sourceY={0}
        targetX={300}
        targetY={0}
        sourcePosition={Position.Right}
        targetPosition={Position.Left}
      />,
    );

    expect(
      screen.getByRole("button", { name: "Remove connection" }),
    ).toBeDefined();
  });
});
