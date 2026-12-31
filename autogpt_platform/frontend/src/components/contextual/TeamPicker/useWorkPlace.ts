import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { findWorkPlace } from "./workPlace";

interface Owner {
  organizationId?: string | null;
  teamId?: string | null;
}

/** The place something saved belongs to, where it can be named. */
export function useWorkPlace(owner: Owner | null | undefined) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const orgs = useOrgTeamStore((state) => state.orgs);
  const teams = useOrgTeamStore((state) => state.teams);
  if (!enabled || !owner) return null;
  return findWorkPlace(
    { orgs, teams },
    owner.organizationId ?? null,
    owner.teamId ?? null,
  );
}
