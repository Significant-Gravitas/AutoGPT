import { describe, expect, it } from "vitest";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { graphsEquivalent } from "./helpers";

const nodes = ["A", "B", "C", "D"].map((id) => ({
  id,
  block_id: "block",
  metadata: {},
  input_default: {},
}));
const link = {
  source_id: "A",
  source_name: "output",
  sink_id: "C",
  sink_name: "input",
};
const current = { name: "Workflow", description: "", nodes, links: [link] };
const saved: GraphModel = {
  ...current,
  nodes: nodes.map((node) => ({
    ...node,
    graph_id: "graph",
    graph_version: 1,
  })),
  user_id: "user",
  created_at: new Date("2026-01-01T00:00:00Z"),
  input_schema: {},
  output_schema: {},
  credentials_input_schema: {},
  has_external_trigger: false,
  has_human_in_the_loop: false,
  has_sensitive_action: false,
  trigger_setup_info: null,
};

describe("graphsEquivalent", () => {
  it.each([{ source_id: "B" }, { sink_id: "D" }])(
    "detects a rewire with unchanged port names: %o",
    (endpoint) => {
      const rewired = { ...current, links: [{ ...link, ...endpoint }] };
      expect(graphsEquivalent(saved, rewired)).toBe(false);
    },
  );

  it("treats the same links in a different order as equivalent", () => {
    const other = { ...link, source_id: "B", sink_id: "D" };
    expect(
      graphsEquivalent(
        { ...saved, links: [link, other] },
        { ...current, links: [other, link] },
      ),
    ).toBe(true);
  });
});
