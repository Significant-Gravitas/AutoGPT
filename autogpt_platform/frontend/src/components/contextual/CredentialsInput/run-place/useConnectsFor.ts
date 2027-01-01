import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { useConnectOwners } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useConnectOwners";
import { useOrgTeamStore } from "@/services/org-team/store";

import type { RunPlace } from "./helpers";

/** Whom the person may connect a service for, where a workflow runs: its team,
 *  or the organization in General. Null for somebody who may not, and while it
 *  isn't known. */
export function useConnectsFor({ orgID, team }: RunPlace): ConnectOwner | null {
  const { teams, org } = useConnectOwners(orgID);
  // A new connection is made in the organization that is open.
  const isOpen = useOrgTeamStore((state) => state.activeOrgID === orgID);
  if (!isOpen) return null;
  if (!team)
    return (
      org && {
        kind: "organization",
        id: org.id,
        name: org.name,
        memberCount: org.memberCount,
      }
    );
  const found = teams.find(({ id }) => id === team.id);
  return found
    ? {
        kind: "team",
        id: found.id,
        name: found.name,
        memberCount: found.member_count,
      }
    : null;
}
