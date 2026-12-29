import { useOrgTeamStore } from "@/services/org-team/store";
import type { ChatDestination } from "../../chatPlace";
import { getChatPlaces } from "./helpers";

// The organization a chat goes to, the places in it, and which of them the
// chat goes to. Null outside a team organization, where there is nothing to
// say. `place` is null when it isn't known, or is a team the person isn't in.
export function useChatPlaces({ organizationID, teamID }: ChatDestination) {
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === organizationID && !org.isPersonal),
  );
  const teams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  if (!organization) return null;

  const places = getChatPlaces(organization, teams, listedTeamIDs);
  const place = [places.organization, ...places.teams].find(
    (candidate) => candidate.teamID === teamID,
  );
  return { ...places, place: place ?? null };
}
