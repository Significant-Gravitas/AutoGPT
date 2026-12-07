import type { GraphModel } from "@/app/api/__generated__/models/graphModel";

type OwnedGraph = Pick<
  GraphModel,
  "owner_type" | "user_id" | "organization_id"
>;

// A person's workflow is theirs to edit. A team's or organization's comes
// whole, with its organization, only to members whose role there lets them
// change it; anyone else gets a stripped copy without one.
export function canEditGraph(graph: OwnedGraph, userId: string) {
  if (graph.owner_type && graph.owner_type !== "USER") {
    return !!graph.organization_id;
  }
  return graph.user_id === userId;
}
