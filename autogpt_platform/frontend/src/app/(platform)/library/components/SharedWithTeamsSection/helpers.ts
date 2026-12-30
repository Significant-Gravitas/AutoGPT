import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { formatDayInSentence } from "@/lib/utils/time";

import { GrantCapability } from "../ShareAgentDialog/helpers";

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

/** "Design can run it · from Nicholas, Dec 11 · starts by itself" */
export function describeForReceiver(args: {
  grant: ReceivedGrantResponse;
  teamName: string;
  sharer: string | null | undefined;
  now: Date;
}) {
  const { grant, teamName, sharer, now } = args;
  const day = formatDayInSentence(grant.created_at, now);
  const can = grant.capability === GrantCapability.Execute ? "run" : "view";
  return [
    `${teamName} can ${can} it`,
    sharer ? `from ${sharer}, ${day}` : `shared ${day}`,
    grant.has_external_trigger && "starts by itself",
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The same on the receiving team's own page, which names whose it is instead:
 *  "From Platform · Nicholas shared it Dec 11 · view only". The server leaves
 *  out the name of a team the person may not see. */
export function describeOnTeamPage(args: {
  grant: ReceivedGrantResponse;
  sharer: string | null | undefined;
  now: Date;
}) {
  const { grant, sharer, now } = args;
  const day = formatDayInSentence(grant.created_at, now);
  const from = grant.from_team_name;
  return [
    from && `From ${from}`,
    sharer
      ? `${sharer} shared it ${day}`
      : `${from ? "shared" : "Shared"} ${day}`,
    grant.capability !== GrantCapability.Execute && "view only",
    grant.has_external_trigger && "starts by itself",
  ]
    .filter(Boolean)
    .join(" · ");
}
