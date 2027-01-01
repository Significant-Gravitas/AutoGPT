import { NAMES } from "@/components/contextual/SharedConnections/google-parts";

/** "Webflow", "Webflow and Notion", "3 connections". */
function nameNeeds(names: string[]) {
  return names.length > 2 ? `${names.length} connections` : NAMES.format(names);
}

/** Under one workflow: "Needs Webflow". Null when it waits for nothing. */
export function describeWorkflowNeeds(names: string[]) {
  return names.length > 0 ? `Needs ${nameNeeds(names)}` : null;
}

/** Of all its workflows: "1 needs Webflow", "2 need a connection". `needs`: what
 *  each of them waits for. */
export function describeAllNeeds(needs: string[][]) {
  const waiting = needs.filter((names) => names.length > 0);
  if (waiting.length === 0) return null;
  return waiting.length === 1
    ? `1 needs ${nameNeeds(waiting[0])}`
    : `${waiting.length} need a connection`;
}
