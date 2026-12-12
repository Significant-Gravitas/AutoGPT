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

describe("graphsEquivalent when node IDs are fresh", () => {
  const placed = (id: string, x: number, input_default = {}) => ({
    id,
    block_id: "block",
    input_default,
    metadata: { position: { x, y: 0 } },
  });
  const wire = (source_id: string, sink_id: string) => ({
    source_id,
    source_name: "output",
    sink_id,
    sink_name: "input",
  });
  const stored = (nodes: ReturnType<typeof placed>[]): GraphModel => ({
    ...saved,
    nodes: nodes.map((node) => ({
      ...node,
      graph_id: "graph",
      graph_version: 1,
    })),
    links: [wire("s1", "s2")],
  });

  it.each([
    ["sort like the saved ones", "c1", "c2"],
    ["sort the other way", "c2", "c1"],
  ])(
    "treats an unchanged graph as equivalent when its new IDs %s",
    (_, a, b) => {
      const canvas = {
        ...current,
        nodes: [placed(a, 0), placed(b, 100)],
        links: [wire(a, b)],
      };
      expect(
        graphsEquivalent(stored([placed("s1", 0), placed("s2", 100)]), canvas),
      ).toBe(true);
    },
  );

  it("matches nodes whose stored inputs come back with their keys reordered", () => {
    const canvas = {
      ...current,
      nodes: [
        placed("c1", 0, { b: "1", a: "2" }),
        placed("c2", 100, { b: "2", a: "1" }),
      ],
      links: [wire("c1", "c2")],
    };
    const graph = stored([
      placed("s1", 0, { a: "2", b: "1" }),
      placed("s2", 100, { a: "1", b: "2" }),
    ]);
    expect(graphsEquivalent(graph, canvas)).toBe(true);
  });

  it("detects a reversed wire between nodes with fresh IDs", () => {
    const canvas = {
      ...current,
      nodes: [placed("c1", 0), placed("c2", 100)],
      links: [wire("c2", "c1")],
    };
    expect(
      graphsEquivalent(stored([placed("s1", 0), placed("s2", 100)]), canvas),
    ).toBe(false);
  });
});
