import { getExpertsLabels } from "@/services/experts/experts-label";
import * as heldRow from "../heldRow";
import * as helpers from "../helpers";
import * as toolCatalog from "../toolCatalog";

// The chain's helpers for a person whose experts are their "team", for tests
// and stories that aren't about what experts are called.

const labels = getExpertsLabels(false);

export function toChainRow(
  part: Parameters<typeof helpers.toChainRow>[0],
  index: number,
) {
  return helpers.toChainRow(part, index, labels);
}

export function getChainHeading(
  rows: helpers.ChainRow[],
  isStreaming: boolean,
) {
  return helpers.getChainHeading(rows, isStreaming, labels);
}

export function applyHeldOutcome(
  row: helpers.ChainRow,
  outcomes: Parameters<typeof heldRow.applyHeldOutcome>[1],
  answers: Parameters<typeof heldRow.applyHeldOutcome>[2] = {},
) {
  return heldRow.applyHeldOutcome(row, outcomes, answers, labels);
}

export function getCatalogLabel(
  tool: string,
  input: unknown,
  state: Parameters<typeof toolCatalog.getCatalogLabel>[2],
  context: Partial<Parameters<typeof toolCatalog.getCatalogLabel>[3]> = {},
) {
  return toolCatalog.getCatalogLabel(tool, input, state, {
    labels,
    ...context,
  });
}
