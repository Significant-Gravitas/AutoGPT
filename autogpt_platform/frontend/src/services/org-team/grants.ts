import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";

// What a team a workflow is shared with can do with it. EXECUTE implies VIEW
// on the backend, so the two are offered as a single either/or choice.
export const GrantCapability = {
  View: "VIEW",
  Execute: "EXECUTE",
} as const;

/** What a sentence calls whoever shared it: their first name, or null for
 *  somebody who left without giving one. */
export function sharerFirstName(
  grant: Pick<ReceivedGrantResponse, "shared_by_name">,
) {
  return grant.shared_by_name?.trim().split(/\s+/)[0] || null;
}

/** The same in a list, where two people with one first name go by their full
 *  names. */
export function sharerNameIn(
  grants: ReceivedGrantResponse[],
  grant: ReceivedGrantResponse,
) {
  const first = sharerFirstName(grant);
  const full = grant.shared_by_name?.trim();
  const isShared = grants.some(
    (other) =>
      sharerFirstName(other) === first && other.shared_by_name?.trim() !== full,
  );
  return first && isShared ? full : first;
}

/** Whether the team can still open it. The server names the workflow of every
 *  share that opens one, if only with an empty name, and sends none for a
 *  share that follows a workflow without an active version. */
export function opensSomething(
  grant: Pick<ReceivedGrantResponse, "graph_name">,
) {
  return grant.graph_name !== null;
}
