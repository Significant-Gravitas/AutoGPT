import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { ReactFlowProvider } from "@xyflow/react";
import { expect, test } from "vitest";
import { NodeContextMenu } from "../NodeContextMenu";

// The ⋮ button in a block's header is an icon alone, so a screen reader needs
// its name (#17608). On the builder page, React Flow keeps a block hidden
// until it has measured it, which happy-dom never does, and a hidden element
// has no accessible name there, so the menu is rendered on its own.
test("a block's menu button is named, and opens the block's actions", async () => {
  render(
    <ReactFlowProvider>
      <NodeContextMenu nodeId="node-1" />
    </ReactFlowProvider>,
  );

  await userEvent
    .setup()
    .click(screen.getByRole("button", { name: "Block actions" }));

  expect(await screen.findByRole("menuitem", { name: "Copy" })).toBeDefined();
  expect(screen.getByRole("menuitem", { name: "Delete" })).toBeDefined();
});
