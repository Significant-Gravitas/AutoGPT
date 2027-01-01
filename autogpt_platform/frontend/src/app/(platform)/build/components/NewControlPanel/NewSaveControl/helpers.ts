import { Graph } from "@/app/api/__generated__/models/graph";
import { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { deepEquals } from "@rjsf/utils";

export const graphsEquivalent = (
  saved: GraphModel | undefined,
  current: Graph | undefined,
): boolean => {
  if (!saved || !current) {
    return false;
  }
  return deepEquals(normalizeGraph(saved), normalizeGraph(current));
};

// Saving gives every node a new ID, so nodes are ordered by their content and
// links name their ends by place in that order, never by ID.
function normalizeGraph(graph: GraphModel | Graph) {
  const nodes = (graph.nodes ?? [])
    .map(({ id, block_id, input_default, metadata }) => {
      const content = { block_id, input_default, metadata };
      return { id: id ?? "", content, key: canonicalJSON(content) };
    })
    .toSorted((a, b) => compare(a.key, b.key) || compare(a.id, b.id));
  const place = new Map(nodes.map((node, i) => [node.id, i]));
  const links = (graph.links ?? [])
    .map((link) =>
      canonicalJSON([
        place.get(link.source_id),
        link.source_name,
        place.get(link.sink_id),
        link.sink_name,
      ]),
    )
    .toSorted(compare);
  return {
    name: graph.name,
    description: graph.description,
    nodes: nodes.map((node) => node.content),
    links,
  };
}

// Stored inputs come back from jsonb with their keys reordered.
function canonicalJSON(value: unknown): string {
  return JSON.stringify(value, (_, v) =>
    v && typeof v === "object" && !Array.isArray(v)
      ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => compare(a, b)))
      : v,
  );
}

function compare(a: string, b: string) {
  return a < b ? -1 : a > b ? 1 : 0;
}
